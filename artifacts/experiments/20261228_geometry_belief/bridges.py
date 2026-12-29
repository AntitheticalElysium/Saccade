"""Judge only. Do the actual comparisons span a disputed part of the original path?
A perfect late alignment is diagnostic, never an input to the learned model.
"""

import time, json
import numpy as np
import resurvey as R
from resurvey import E, K, I, ROOT, TIMES
from hidden import l2
from collections import defaultdict


def span(z):
    return l2(z[:, 0] - z[:, 1])


def check(g):
    raw = E.sensor(g)
    trace = K.CE.supplied(g, "good_late")
    p = trace["pose"]
    stamp = TIMES[::8]
    old = trace["s"][:, ::8]
    cut = np.array([I.boundary(g, j) for j in range(len(p))])
    exact, over = R.top(raw, p, old, cut)
    counts = np.load(E.OUT / f"survey{g}.npz")["all_counts"]
    inputs = np.load(R.FOLDER / f"{g}.npz")
    distance = np.c_[np.zeros(len(p)), l2(np.diff(p[:, :, :2], axis=1)).cumsum(1)]
    answers = []
    for i in range(2):
        q = R.scene(g, i, raw, "estimated", trace)
        s, j, t, b, ids = [q[k] for k in ("s", "j", "q", "boundary", "ids")]
        assert np.array_equal(s, inputs[f"{i}_estimated_s"])
        assert np.all(s < b[:, None]) and np.all(b == cut[j] + 1)
        a, d = np.sort(s, axis=1).T
        path = distance[j, d] - distance[j, a]
        valid = (stamp[None, :, None] >= b[:, None, None]) & (stamp[None, :, None] < t[:, None, None])
        relevant = old[j] < d[:, None, None]
        valid = valid & (old[j] < cut[j][:, None, None])
        visible_old = (counts[j[:, None, None, None], old[j, :, :, None], ids[:, None, None, :]] > 0).any(-1)
        support = over.numpy()[j] & valid
        # Each visually usable comparison could constrain some of the earlier, uncertain interval.
        start = np.maximum(a[:, None, None], old[j])
        covered = (distance[j, d, None, None] - distance[j[:, None, None], start]).clip(min=0)
        frac = covered / path.clip(min=1e-8)[:, None, None]
        assert frac.max() < 1.00001
        z = {}
        z["different_sources"] = (a != d).astype(float)
        z["nonzero_path"] = (path > 1e-6).astype(float)
        z["span"] = path
        for name, mask in [("possible", valid), ("linked", support), ("hidden", support & ~visible_old)]:
            k = (frac * mask).max((1, 2))
            z[name + "_any"] = mask.any((1, 2)).astype(float)
            z[name + "_part"] = (k > 0).astype(float)
            z[name + "_half"] = (k >= 0.5).astype(float)
            z[name + "_full"] = (k >= 0.999999).astype(float)
            z[name + "_share"] = k
            z[name + "_count"] = (mask & relevant).sum((1, 2))
        # A physical headroom control on the two original cameras.
        # For the diagnostic only, assume trusted translation for each eligible link,
        # correct late steps and linearly interpolate at other filing dates.
        # The same allocation of reports and their recorded rays stays fixed.
        original = p[j[:, None], s, :2]
        truth = span(raw["pose"][j[:, None], s, :2])
        z["initial_camera"] = abs(span(original) - truth)
        z["initial_point"] = abs(span(q["archive"]) - q["distance"])
        assert np.allclose(z["initial_point"], inputs[f"{i}_estimated_time_file_distance"], atol=1e-5)
        for label, mask in [("linked", support), ("hidden", support & ~visible_old)]:
            updates = []
            for r, (lane, source) in enumerate(zip(j, s)):
                eligible = mask[r]
                moments = np.r_[old[lane][eligible], cut[lane]]
                coords = distance[lane, moments]
                shift = np.r_[exact.numpy()[lane][eligible], np.zeros((1, 2))]
                order = np.argsort(coords)
                date = distance[lane, source]
                updates.append(
                    np.stack([np.interp(date, coords[order], shift[order, l]) for l in range(2)], 1)
                )
            u = np.asarray(updates)
            z[label + "_camera"] = abs(span(original + u) - truth)
            z[label + "_point"] = abs(span(q["archive"] + u) - q["distance"])
            for key in ("camera", "point"):
                z[label + "_" + key + "_saved"] = z["initial_" + key] - z[label + "_" + key]
        answers.append(z)
    return {k: np.mean([m[k] for m in answers], 0) for k in answers[0]} | {
        k: q[k] for k in ("maze", "ids", "q")
    }


def report(groups):
    table = [check(g) for g in groups]
    z = {k: np.concatenate([p[k] for p in table]) for k in table[0]}
    assert len(z["maze"]) == 988
    order = np.argsort(-z["q"])
    _, which = np.unique(np.c_[z["maze"], z["ids"]][order], axis=0, return_index=True)
    result = {}
    for name, idx in [("all", np.arange(len(order))), ("one", order[which])]:
        maze = z["maze"][idx]
        out = result[name] = dict(walks=len(np.unique(maze)), questions=len(idx))
        for k, v in z.items():
            if k in ("maze", "ids", "q"):
                continue
            out[k] = E.interval(v[idx], maze)
        print(
            name,
            out["questions"],
            *[
                f"{k}={out[k][0]:.3f}"
                for k in (
                    "linked_any",
                    "linked_part",
                    "linked_half",
                    "hidden_half",
                    "initial_camera",
                    "linked_camera_saved",
                    "hidden_camera_saved",
                    "hidden_point_saved",
                )
            ],
        )
    (ROOT / "bridges.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    report(R.GROUPS)
