"""Falsify a common trust estimate with stationary and shifted noise regimes.
Grade the frozen selection. The clean recording is opened for judging and for generating the ablated sensor.
"""

import json, sys, time
import numpy as np
from unittest.mock import patch
from collections import defaultdict
from pathlib import Path
import torch
import interval_fit as I
import interval_data as D
import walk_data as W
import confidence as L
import confidence_eval as CE
import instrument_check as IC
import transfer as X
import trust as T
from walk_data import E, ROOT, TIMES, RUN, CONDITIONS, SIGNALS
from survey import turn

REGIMES = (*CONDITIONS, *IC.NEW)
EXTRA = D.EXTRA


def boundary(g, j):
    # Balance direction, size, timing and policy. Independent of the measured outcomes.
    return (350, 650)[(j // 2 + g) % 2] if g in EXTRA else 500


def changes(poses, g, cond):
    if cond not in ["slip_late", "good_late"]:
        return IC.variable(poses, g, cond)
    streams = []
    for j, p in enumerate(poses.astype("float64")):
        n = boundary(g, j)
        rng = np.random.default_rng([28439, g, j])
        measured = W.drift.between(p[:-1], p[1:])
        steps = W.drift.sensed(p, W.drift.ROBOTS["poor"], rng)
        if cond == "slip_late":
            steps[:n] = measured[:n]
        else:
            steps[n:] = measured[n:]
        obs = W.optics.integrate(torch.from_numpy(steps))
        streams.append(np.vstack([np.zeros(3), obs.numpy()]))
    return np.stack(streams).astype("float32")


def prepare():
    with (
        patch.object(X, "GROUPS", EXTRA),
        patch.object(W, "CONDITIONS", REGIMES),
        patch.object(W, "perceived", changes),
    ):
        X.make()
    for g in EXTRA:
        D.build(g, REGIMES)


def summarize(record):
    out = {}
    for name, m in [
        ("all", np.ones_like(record[0]["s"], dtype=bool)),
        ("first", record[0]["t"] <= record[0]["switch"]),
        ("across", (record[0]["s"] <= record[0]["switch"]) & (record[0]["t"] > record[0]["switch"])),
        ("later", record[0]["s"] > record[0]["switch"]),
    ]:
        if not m.any():
            continue
        y = record[0]["maze"][m]
        table = out[name] = dict(n=int(m.sum()), worlds=len(np.unique(y)))
        get = lambda k: np.stack([r[k][m] for r in record])
        for mode in (
            "before",
            "temporal",
            "trusted",
            "picked",
            *[a + "-" + b for a in I.NAMES for b in I.TYPES],
        ):
            z = get(mode)
            avg = z.mean(0)
            val = lambda k: E.interval(avg - get(k).mean(0), y)
            table[mode] = dict(
                placement=E.interval(avg, y),
                gain=val("before"),
                vs_trusted=val("trusted"),
                by_seed=z.mean(1).tolist(),
            )
            if mode + "_weight" in record[0]:
                table[mode]["weight"] = float(get(mode + "_weight").mean())
    return out


def select(name):
    if name == "dev":
        return E.DEV, W.old_queries(), CONDITIONS
    groups = dict(probe=(140, 141), turns=(130, 131), sensor=IC.TEST, extra=EXTRA)[name]
    f, _ = X.panel(groups)
    return groups, f, (REGIMES if name in ["extra", "sensor"] else CONDITIONS)


@torch.no_grad()
def grade(name):
    decision = json.loads((ROOT / "interval_fit.json").read_text())
    pick = decision["winner"]
    groups, questions, kinds = select(name)
    nets = {seed: L.restore("time", seed)[0] for seed in E.SEEDS}
    models = {(m, t, s): I.saved(m, t, s)[0] for s in E.SEEDS for m in I.NAMES for t in I.TYPES}
    cal = T.selected()
    clock = time.monotonic()
    results = {}
    one = {}
    for cond in kinds:
        bundles = defaultdict(list)
        for g in groups:
            pop, rho = CE.static(RUN / f"population{g}.npz")
            data = CE.supplied(g, cond)
            local = D.ready(g, cond)
            truth = E.sensor(g)
            j, s, _, t, c = questions[questions[:, 0] == g, 1:].T
            edge = np.asarray([boundary(g, i) for i in j])
            for k, source in enumerate(SIGNALS):
                for i, seed in enumerate(E.SEEDS):
                    net = nets[seed]
                    p = CE.params(net, data, source, i, TIMES[::8])
                    active = CE.sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (pop[i], rho))
                    m, b, h, q, predict, feat, present = T.output_at(
                        net, p, active, questions, data, truth, g, source
                    )
                    weights = T.readout(feat, cal[str(seed)])["selected"]
                    weights[~torch.as_tensor(present)] = 0
                    stats = dict(
                        t=t,
                        s=s,
                        maze=m,
                        switch=edge,
                        before=b.astype(float),
                        temporal=predict(q).astype(float),
                        trusted=predict(q * weights[:, None]).astype(float),
                        trusted_weight=weights.numpy(),
                    )
                    for mech in I.NAMES:
                        for typ in I.TYPES:
                            reader = models[mech, typ, seed]
                            trace = reader.evidence(local[:, k])
                            v = reader.confidence(
                                feat[:, 1:3],
                                trace,
                                torch.as_tensor(j),
                                torch.as_tensor(t),
                                torch.as_tensor(s),
                            )
                            v[~torch.as_tensor(present)] = 0
                            tag = mech + "-" + typ
                            stats[tag] = predict(q * v[:, None]).astype(float)
                            stats[tag + "_weight"] = v.numpy()
                    stats["picked"] = stats[pick]
                    stats["picked_weight"] = stats[pick + "_weight"]
                    if cond in ("clean", "poor"):
                        one[g, i, k, cond] = {l: y[t <= edge] for l, y in stats.items()}
                    elif cond in IC.NEW[1:]:
                        previous = one[g, i, k, "clean" if cond == "slip_late" else "poor"]
                        for tag in ("picked", "picked_weight", "trusted", "before"):
                            gap = float(abs(stats[tag][t <= edge] - previous[tag]).max())
                            if tag == "picked_weight":
                                assert gap < 1.0e-3, (gap, g, i, k, cond)
                            else:
                                assert gap == 0, (tag, gap, g, i, k, cond)
                    bundles[source, i].append(stats)
        for src in SIGNALS:
            key = cond + "-" + src
            payload = [
                {f: np.concatenate([v[f] for v in bundles[src, i]]) for f in bundles[src, i][0]}
                for i in range(2)
            ]
            r = results[key] = summarize(payload)
            z = r["all"]
            print(
                name,
                key,
                *[round(z[n]["placement"][0], 4) for n in ("before", "trusted", "picked")],
                np.round(z["picked"]["vs_trusted"], 4),
                round(time.monotonic() - clock, 1),
                flush=True,
            )
            if cond in IC.NEW[1:]:
                print(
                    "first across later",
                    [
                        (part, round(r[part]["picked"]["gain"][0], 4), round(r[part]["picked"]["weight"], 2))
                        for part in ("first", "across", "later")
                    ],
                    flush=True,
                )
            if name in ("dev", "probe", "turns"):
                former = json.loads((ROOT / f"trust_{name}.json").read_text())[key]["selected"]["score"][0]
                assert abs(former - z["trusted"]["placement"][0]) < 1e-7
    (ROOT / f"interval_{name}.json").write_text(
        json.dumps(dict(choice=pick, results=results), indent=1) + "\n"
    )


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a == "prepare":
            prepare()
        else:
            grade(a)
