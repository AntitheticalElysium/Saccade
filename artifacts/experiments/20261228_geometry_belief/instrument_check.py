"""Keep the calibration, agreements and update rates fixed on new sensor histories."""

from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
import numpy as np, torch, time, json, sys
import transfer as X, trust as T, confidence as L, confidence_eval as CE, walk_data as W
from walk_data import E, RUN, CONDITIONS, SIGNALS, ROOT, drift, optics
from survey import turn

TEST = (136, 137)
NEW = ("medium", "slip_late", "good_late")
OLD = W.perceived


def variable(x, g, kind):
    if kind in CONDITIONS:
        return OLD(x, g, kind)
    streams = []
    for j, p in enumerate(x.astype("float64")):
        rng = np.random.default_rng([28439, g, j])
        clean = drift.between(p[:-1], p[1:])
        level = (0.035, 0.035, 3.0) if kind == "medium" else drift.ROBOTS["poor"]
        m = drift.sensed(p, level, rng)
        # First 500 executed steps are clean in slip_late. After step 500 the same
        # displacement errors apply as on the consistently poor stream. No reset.
        if kind == "slip_late":
            m[:500] = clean[:500]
        if kind == "good_late":
            m[500:] = clean[500:]
        v = optics.integrate(torch.from_numpy(m)).numpy()
        streams.append(np.vstack([np.zeros(3), v]))
    return np.stack(streams).astype("float32")


def prepare():
    with (
        patch.object(X, "GROUPS", TEST),
        patch.object(W, "CONDITIONS", (*CONDITIONS, *NEW)),
        patch.object(W, "perceived", variable),
    ):
        X.make()


def aggregation(items):
    m, t, s = items[0]["maze"], items[0]["t"], items[0]["s"]
    n = np.arange(len(t))
    output = {}
    for kind, ok in [
        ("all", n >= 0),
        ("first", t <= 500),
        ("crosses", (s <= 500) & (t > 500)),
        ("later", s > 500),
    ]:
        q = {}
        if not ok.any():
            continue
        score = lambda k: np.stack([z[k][ok] for z in items])
        avg = lambda k: score(k).mean(0)
        q["n"] = int(ok.sum())
        q["mazes"] = len(np.unique(m[ok]))
        for key in ("bare", "shared", "time", "calibrated"):
            data = avg(key)
            q[key] = dict(
                placement=E.interval(data, m[ok]),
                vs_bare=E.interval(data - avg("bare"), m[ok]),
                by_seed=score(key).mean(1).tolist(),
            )
        q["relative_to_shared"] = E.interval(avg("calibrated") - avg("shared"), m[ok])
        q["relative_to_raw"] = E.interval(avg("calibrated") - avg("time"), m[ok])
        q["trust"] = E.interval(avg("confidence"), m[ok])
        output[kind] = q
    return output


@torch.no_grad()
def grade():
    cases, info = X.panel(TEST)
    out = {}
    decision = T.selected()
    models = {(a, k): L.restore(a, k)[0] for a in ["shared", "time"] for k in E.SEEDS}
    cache = {}
    first = {}
    for cond in (*CONDITIONS, *NEW):
        buckets = defaultdict(list)
        for g in TEST:
            tru = E.sensor(g)
            pop, steps = CE.static(RUN / f"population{g}.npz")
            data = CE.supplied(g, cond)
            raw = cases[cases[:, 0] == g]
            for i, k in enumerate(E.SEEDS):
                for source in SIGNALS:
                    table = {}
                    for name in ("shared", "time"):
                        net = models[name, k]
                        p = CE.params(net, data, source, i, W.TIMES[::8])
                        active = CE.sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (pop[i], steps))
                        m, b, field, where, predict, feat, avail = T.output_at(
                            net, p, active, cases, data, tru, g, source
                        )
                        table[name] = predict(where).astype(float)
                        if name == "time":
                            a = T.readout(feat, decision[str(k)])["selected"]
                            a[~torch.as_tensor(avail)] = 0
                            table.update(
                                calibrated=predict(a[:, None] * where).astype(float),
                                bare=b.astype(float),
                                maze=m,
                                confidence=a.numpy(),
                                t=raw[:, 4],
                                s=raw[:, 2],
                            )
                    buckets[source, i].append(table)
        out[cond] = {}
        for source in SIGNALS:
            merged = [
                {k: np.concatenate([r[k] for r in buckets[source, i]]) for k in buckets[source, i][0]}
                for i in range(2)
            ]
            # A change in the unobserved future quality of the step sensor is not allowed to affect earlier answers.
            earlier = np.stack([o["calibrated"][o["t"] <= 500] for o in merged])
            if cond in ("clean", "poor"):
                first[cond, source] = earlier
            elif cond in ("slip_late", "good_late"):
                key = "clean" if cond == "slip_late" else "poor"
                assert np.array_equal(earlier, first[key, source]), (
                    cond,
                    source,
                    np.sum(earlier != first[key, source]),
                )
            r = aggregation(merged)
            out[cond][source] = r
            print(
                cond,
                source,
                *[round(r["all"][a]["placement"][0], 4) for a in ("bare", "shared", "time", "calibrated")],
                np.round(r["all"]["calibrated"]["vs_bare"], 4),
                flush=True,
            )
    (ROOT / "instruments.json").write_text(json.dumps(dict(groups=info, results=out), indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        grade()
