"""Carry a spatial interpretation forward while its queried target is invisible.
Selection of the testing interval and the quality judge use the simulator. The field and the candidate search do not.
"""

import numpy as np
import torch, time, json
from collections import defaultdict
import trust as T
from trust import E, L, W, CE, ROOT, RUN, TIMES
import survey
from survey import turn, OUT, PICK
from decode import SEEDS
from cohort import RAY
from hidden_sensory import ROOT as OBJ


def l2(t):
    return np.linalg.norm(t, axis=-1)


def unit(t):
    return t / l2(t).clip(1.0e-5)[..., None]


def angle(t, r):
    return np.rad2deg(np.arccos((unit(t) * unit(r)).sum(-1).clip(-1, 1)))


@torch.no_grad()
def compute(g, condition, source, i, sensor, truth, static, data, models, stamp):
    # Use every class that had >=25 pixels and then no further pixels for at least 65 steps.
    pixels = sensor["all_counts"]
    age = sensor["when"]
    r = sensor["where"]
    ok = (age >= 65) & (sensor["noticed"] < 1500) & (l2(r) > 0.05) & sensor["present"]
    j, v, obj = np.where(ok)
    q = PICK[v]
    dot = unit(r)
    i0, i1 = np.triu_indices(6, 1)
    eligible = ok[:, :, i0] & ok[:, :, i1] & ((dot[:, :, i0] * dot[:, :, i1]).sum(-1) < 0.5)
    ia, iv, ip = np.where(eligible)
    paired = np.stack([i0[ip], i1[ip]], 1)
    refs = np.full(ok.shape, -1, int)
    refs[j, v, obj] = np.arange(len(q))
    track = refs[ia[:, None], iv[:, None], paired]
    assert (track >= 0).all()
    # The evaluation harness dates a disappearance. The detector alone selects the report within that prefix.
    end = q - age[j, v, obj] + 1
    assert np.all(end <= q - 64)
    seen = np.load(OBJ / f"{g}-{SEEDS[i]}.npz")["reports"]
    s, k, hit = seen[j, end - 1, obj].T
    assert (s < end).all() and (k < 81).all()
    same = (seen[j, q, obj, :2] == np.stack((s, k), 1)).all(1)
    start = data["pose"][j, s]
    filed = turn(start[:, 2], RAY[k, :2] * truth[source][j, s, k, None]) + start[:, :2]
    now = data["pose"][j, q]

    def rel(d):
        return turn(-now[:, 2], filed + d - now[:, :2])

    old = rel(0.0)
    common_end = end[track].max(-1)
    assert (q[track] == PICK[iv, None]).all()
    # Did any comparison during the later interval re-open a view with any target pixels?
    which = TIMES[::8]
    targets = data["s"][:, ::8]
    touched = pixels[np.arange(24)[:, None, None], targets] > 0
    had = touched[j, :, :, obj].any(-1)

    def isolated(until):
        during = (which[None] >= until[:, None]) & (which[None] < q[:, None])
        return ~((during & had).any(-1))

    h1 = (which[None] >= common_end[:, None]) & (which[None] < PICK[iv, None])
    # Exclude a test where either hidden item could be consulted as an immediate landmark.
    independent = ~(h1 & had[track].any(1)).any(1)
    assert not ((pixels[j, end - 1, obj] == 0).any())
    truth_xy = r[j, v, obj]
    predictions = {"file": old}
    pairs = {"file": old[track]}
    each = E.SEEDS[i]
    for kind in ("shared", "time"):
        m = models[kind, i]
        c = CE.params(m, data, source, i, which)
        pop = CE.sequence(c, m.head.softmax(0).view(1, 4, 1, 1), (static[0][i], static[1]))
        key = c[0][j, s]
        raw = (pop[j, q] @ key[..., None]).squeeze(-1)
        if kind == "shared":
            predictions[kind] = rel(raw.numpy())
            pairs[kind] = predictions[kind][track]
            continue
        signals = T.trace(pop[:, which], *c[2:])

        def query(index, t):
            z = pop[j[index], t]
            val = (z @ key[index][..., None]).squeeze(-1)
            windows = (t - 130) // 8
            f = T.features(signals[j[index], windows.clip(min=0)], val, z)
            confidence = T.readout(f, stamp[str(each)])["selected"]
            confidence[windows < 0] = 0.0
            return (val * confidence[:, None]).numpy()

        ask = np.arange(len(q))
        live = query(ask, q)
        frozen = query(ask, end)
        locked = query(track.ravel(), np.repeat(common_end, 2)).reshape(len(track), 2, 2)
        predictions.update(time=rel(raw.numpy()), calibrated=rel(live), frozen=rel(frozen))
        pairs.update(
            time=predictions["time"][track],
            calibrated=predictions["calibrated"][track],
            frozen=turn(-now[track, 2], filed[track] + locked - now[track, :2]),
        )
    assert np.isfinite(predictions["calibrated"]).all()
    single = {
        "maze": 24 * g + j,
        "goal": obj == sensor["goal"][j, v],
        "isolated": isolated(end),
        "sensor": hit,
        "kept": same,
    }
    pair = {
        "maze": 24 * g + ia,
        "isolated": independent,
        "nongoal": (paired != sensor["goal"][ia, iv, None]).all(1),
    }
    span = lambda x: l2(x[:, 0] - x[:, 1])
    for k, y in predictions.items():
        single[k + "_meters"] = l2(y - truth_xy)
        single[k + "_deg"] = angle(y, truth_xy)
        pair[k + "_length"] = abs(span(pairs[k]) - span(truth_xy[track]))
    # One shared pose shift must preserve separation, even though it can improve bearings.
    assert np.max(np.abs(pair["shared_length"] - pair["file_length"])) < 2.0e-5
    return single, pair


def bundle(allcases):
    pairs = []
    for i in range(2):
        cases = [v[i] for v in allcases]
        pairs.append({k: np.concatenate([v[k] for v in cases]) for k in cases[0]})
    return pairs


def summarize(rows):
    output = {}
    for tag, i in [("single", 0), ("pair", 1)]:
        a, b = rows[0][i], rows[1][i]
        assert np.array_equal(a["maze"], b["maze"])
        samples, maze = len(a["maze"]), a["maze"]
        masks = dict(all=np.ones(samples, dtype=bool), isolated=a["isolated"] & b["isolated"])
        if i == 0:
            masks.update(nongoal=~a["goal"])
            output["same_file"] = float((a["kept"].mean() + b["kept"].mean()) * 0.5)
            output["identity"] = float((a["sensor"].mean() + b["sensor"].mean()) * 0.5)
        else:
            masks.update(nongoal=a["nongoal"])
        for name, eligible in masks.items():
            rep = output[tag + "_" + name] = dict(n=int(eligible.sum()), mazes=len(np.unique(maze[eligible])))
            for metric in ["meters", "deg"] if i == 0 else ["length"]:

                def get(k):
                    return np.stack([v[f"{k}_{metric}"][eligible] for v in [a, b]])

                perf = rep[metric] = {}
                cal = get("calibrated")
                for key in ("file", "shared", "time", "frozen", "calibrated"):
                    val = get(key)
                    perf[key] = dict(
                        error=E.interval(val.mean(0), maze[eligible]),
                        to_calibrated=E.interval((val - cal).mean(0), maze[eligible]),
                        fit_gain=(val - cal).mean(1).tolist(),
                    )
    return output


def run():
    tic = time.monotonic()
    models = {(k, i): L.restore(k, s)[0] for k in ["time", "shared"] for i, s in enumerate(E.SEEDS)}
    doc = {}
    for condition in T.CONDITIONS:
        cache = defaultdict(list)
        for g in E.DEV:
            sensor = dict(np.load(OUT / f"survey{g}.npz"))
            truth = E.sensor(g)
            samples = CE.static(RUN / f"population{g}.npz")
            data = CE.supplied(g, condition)
            for k in T.SIGNALS:
                for i in range(2):
                    out = compute(g, condition, k, i, sensor, truth, samples, data, models, T.selected())
                    cache[k, i].append(out)
        for k in T.SIGNALS:
            stats = summarize([bundle(cache[k, i]) for i in range(2)])
            doc[condition + "-" + k] = stats
            for name, metric in [
                ("single_all", "meters"),
                ("single_isolated", "meters"),
                ("pair_all", "length"),
                ("pair_isolated", "length"),
            ]:
                z = stats[name][metric]
                print(
                    condition,
                    k,
                    name,
                    stats[name]["n"],
                    *[round(z[key]["error"][0], 4) for key in ("file", "shared", "frozen", "calibrated")],
                    "frozen-to-now",
                    np.round(z["frozen"]["to_calibrated"], 4),
                    flush=True,
                )
        print("time", time.monotonic() - tic, flush=True)
    (ROOT / "hidden.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    run()
