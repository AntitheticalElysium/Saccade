"""Cue, address, posterior and acuity after a look. Cluster paired inferences by maze."""

import numpy as np
from scipy.special import log_softmax
from eye_scores import D, estimate, emit, groups


def run():
    files = sorted((D / "run" / "pathways").glob("*.npz"))
    data = [dict(np.load(p)) for p in files]
    dat = {k: np.concatenate([z[k] for z in data]) for k in data[0]}
    q = dat["raw"].astype(float)
    labels = dat["labels"].astype(int)
    records = {"id": np.column_stack([dat["id"], dat["location"]])}
    assert len(q) == 332 and np.all(np.isfinite(q))
    ck = dat["matched"]
    assert ck[:, 2].mean() > 0.96
    out = dict(agreement=ck[:, 2].mean(), mean=ck.mean(0), worst=ck.max(0), shape=q.shape)
    ids = dat["id"][:, 0]
    teacher = labels[:, :, None, None, None]
    scores = np.take_along_axis(log_softmax(q[:, :, :, :49], -1), teacher, axis=-1)[..., 0]
    acts = q[:, :, :, :49].argmax(-1)
    right = acts == teacher[..., 0]
    name = "prior same_state no_new_input belief_only direct_only complete wrong_task_belief".split()
    mean = lambda a: a.mean((1, 2))
    compare = {}
    hi = acts[:, :, 5]
    for j, n in enumerate(name):
        compare[n + "_logp"] = mean(scores[:, :, j])
        compare[n + "_switch"] = mean(acts[:, :, j] != acts[:, :, 0])
        compare[n + "_from_full"] = mean(acts[:, :, j] != hi)
        compare[n + "_cost"] = mean(scores[:, :, 5] - scores[:, :, j])
        compare[n + "_hit"] = mean(right[:, :, j])
        compare[n + "_both"] = right[:, :, j].all(1).mean(1)
        compare[n + "_task_effect"] = mean((right[:, :, j].astype(float) - (acts[:, :, j] == labels[:, ::-1, None])))
    base, posterior, direct, full = [scores[:, :, j] for j in [2, 3, 4, 5]]
    compare["posterior_attribution"] = 0.5 * mean(full - direct + posterior - base)
    compare["direct_attribution"] = 0.5 * mean(full - posterior + direct - base)
    compare["extra_transform"] = mean(scores[:, :, 1] - scores[:, :, 0])
    compare["extra_history"] = mean(scores[:, :, 2] - scores[:, :, 1])
    compare["total_gain"] = mean(scores[:, :, 5] - scores[:, :, 0])
    np.testing.assert_allclose(
        sum(compare[k] for k in ["posterior_attribution", "direct_attribution", "extra_transform", "extra_history"]),
        compare["total_gain"],
        atol=1.0e-9,
    )

    def center(x):
        return x - x.mean(-1, keepdims=True)

    for j, k in [(5, "whole"), (4, "direct"), (3, "belief")]:
        a = q[:, :, j, :49]
        b = np.roll(a, -24, axis=2)
        ba = q[:, :, j, 49:98]
        ab = np.roll(q[:, :, j, 98:], -24, axis=2)
        # First index is the content's location. Second index is the address.
        for label, r, s in [("content", a - ba, ab - b), ("address", a - ab, ba - b), ("natural", a - b, a - b)]:
            compare[k + "_" + label + "_rms"] = np.sqrt(0.5 * ((center(r) ** 2 + center(s) ** 2).mean((1, 2, 3))))
            flip = lambda x, y: x.argmax(-1) != y.argmax(-1)
            if label == "natural":
                w = mean(flip(a, b))
            elif label == "content":
                w = 0.5 * (mean(flip(a, ba)) + mean(flip(ab, b)))
            else:
                w = 0.5 * (mean(flip(a, ab)) + mean(flip(ba, b)))
            compare[k + "_" + label + "_changes"] = w
    for tag, mask in groups(records).items():
        if not mask.any():
            continue
        row = estimate(np.stack([v[mask] for v in compare.values()]), ids[mask])
        out[tag] = dict(n=int(mask.sum()), games=len(np.unique(ids[mask])), **dict(zip(compare, row)))
    for k, v in out["redraw"].items():
        print(k, np.round(v, 6))
    emit("pathways", out)


if __name__ == "__main__":
    run()
