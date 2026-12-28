"""Information available in a later link, distinct from the value of knowing which link.
All manipulations use the settled probe questions and a privileged recovery moment.
"""

import json, time
from collections import defaultdict
import torch, numpy as np
import bridges as B
from bridges import span, R, E, ROOT, TIMES, I, K
from hidden import l2
from survey import turn


def unit(a):
    return a / l2(a)[..., None].clip(min=1.0e-8)


def snapshots(g):
    raw = E.sensor(g)
    trace = K.CE.supplied(g, "good_late")
    p = trace["pose"]
    stamp = TIMES[::8]
    old = trace["s"][:, ::8]
    cut = np.array([I.boundary(g, j) for j in range(len(p))])
    exact, over = R.top(raw, p, old, cut)
    exact = exact.numpy()
    counts = np.load(E.OUT / f"survey{g}.npz")["all_counts"]
    distance = np.c_[np.zeros(len(p)), l2(np.diff(p[:, :, :2], axis=1)).cumsum(1)]
    results = []
    for i in range(2):
        q = R.scene(g, i, raw, "estimated", trace)
        s, j, t, b, ids = [q[k] for k in ("s", "j", "q", "boundary", "ids")]
        valid = (
            (stamp[None, :, None] >= b[:, None, None])
            & (stamp[None, :, None] < t[:, None, None])
            & (old[j] < cut[j][:, None, None])
        )
        blind = ~(counts[j[:, None, None, None], old[j, :, :, None], ids[:, None, None, :]] > 0).any(-1)
        eligible = over.numpy()[j] & valid & blind
        estimated = trace["estimated"][i, :, ::8]
        sensed = trace["correct"][i, :, ::8]
        original = p[j[:, None], s, :2]
        truth = span(raw["pose"][j[:, None], s, :2])
        z = {
            "camera_file": abs(span(original) - truth),
            "object_file": abs(span(q["archive"]) - q["distance"]),
        }
        for label, signal, mask in [
            ("visible", estimated, valid & blind),
            ("aligned", estimated, eligible),
            ("range", sensed, eligible),
            ("size_given", unit(estimated) * l2(exact)[..., None], eligible),
            ("direction_given", unit(exact) * l2(estimated)[..., None], eligible),
            ("reverse", -estimated, eligible),
            ("perfect", exact, eligible),
        ]:
            updates = []
            for r, (lane, source) in enumerate(zip(j, s)):
                use = mask[r]
                coords = distance[lane, np.r_[old[lane][use], cut[lane]]]
                shift = np.r_[signal[lane][use], np.zeros((1, 2))]
                order = np.argsort(coords)
                date = distance[lane, source]
                updates.append(
                    np.stack([np.interp(date, coords[order], shift[order, l]) for l in range(2)], 1)
                )
            u = np.asarray(updates)
            z["camera_" + label] = abs(span(original + u) - truth)
            z["object_" + label] = abs(span(q["archive"] + u) - q["distance"])
        results.append(z)
    return {k: np.mean([a[k] for a in results], 0) for k in results[0]} | {
        k: q[k] for k in ("maze", "ids", "q")
    }


def run():
    data = [snapshots(g) for g in R.GROUPS]
    z = {k: np.concatenate([a[k] for a in data]) for k in data[0]}
    out = {}
    order = np.argsort(-z["q"])
    _, which = np.unique(np.c_[z["maze"], z["ids"]][order], axis=0, return_index=True)
    baseline = json.loads((ROOT / "bridges.json").read_text())
    for title, idx in [("all", np.arange(len(order))), ("one", order[which])]:
        maze = z["maze"][idx]
        result = out[title] = dict(questions=len(idx), walks=len(np.unique(maze)))
        for metric in ("camera", "object"):
            ref = z[metric + "_file"][idx]
            for k in z:
                if k.startswith(metric + "_"):
                    result[k] = dict(
                        error=E.interval(z[k][idx], maze), gain=E.interval(ref - z[k][idx], maze)
                    )
                    print(title, k, np.round(result[k]["gain"], 4))
            oracle = baseline[title]["hidden_" + ("camera" if metric == "camera" else "point") + "_saved"][0]
            assert abs(result[metric + "_perfect"]["gain"][0] - oracle) < 0.00001
    (ROOT / "vector_information.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
