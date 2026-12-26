"""Aggregate handoff tests. Check the single-stage controls and paired real-instruction effects."""

import sys, json
import numpy as np
from scipy.special import log_softmax
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from paired import estimate


def read(src):
    raw = D / "run" / src
    labels = [x[0] for x in json.loads((raw / "models.json").read_text())]
    cases = [dict(np.load(p)) for p in sorted(raw.glob("*.npz"))]
    events = np.concatenate([q["events"] for q in cases])
    world = np.concatenate([np.full(len(q["best"]), q["index"]) for q in cases])
    teacher = np.concatenate([q["best"] for q in cases]).astype(int)
    arms = list(dict.fromkeys(q.split("_", 2)[-1] for q in labels))
    seeds = list(dict.fromkeys("_".join(q.split("_", 2)[:2]) for q in labels))
    indices = np.array([[labels.index(seed + "_" + kind) for kind in arms] for seed in seeds])
    ck = np.concatenate([q["accuracy"] for q in cases])
    print("actual match", len(events), ck[:, :, 0].max(), ck[:, :, 1].mean())
    assert len(events) == 332 and ck[:, :, 1].mean() > 0.96
    # [case, seed, kind, early, late, crop, action].
    values = np.concatenate([q["y"] for q in cases])[:, indices]
    y = log_softmax(values.astype(float), -1)
    loc = np.arange(2)

    def utility(i, j):
        raw = y[:, :, :, i, j]
        return np.take_along_axis(raw, teacher[:, None, None, :, None, None], axis=-1)[..., 0]

    ref, pre, post, both = [utility(i, j)[..., :49] for i, j in [(loc, loc), (1 - loc, loc), (loc, 1 - loc), (1 - loc, 1 - loc)]]
    score = utility(loc, loc)
    action = y[:, :, :, loc, loc].argmax(-1)
    a = action[..., :49]
    blur = action[..., 49:]
    ok = a == teacher[:, None, None, :, None]
    mean = lambda z: z.mean((-2, -1))
    sharp = mean(score[..., :49] - score[..., 49:])
    aware = ref.max(-1).mean(-1)
    single = ref.mean(-2).max(-1)
    precon = 0.5 * mean(ref - pre + post - both)
    postcon = 0.5 * mean(ref - post + pre - both)
    if "early" in arms:
        assert np.max(abs(postcon[:, :, arms.index("early")])) < 1e-6
    if "late" in arms:
        assert np.max(abs(precon[:, :, arms.index("late")])) < 1e-6
    q = {
        "both": ok.all(-2).mean(-1),
        "change": (a[:, :, :, 0] != a[:, :, :, 1]).mean(-1),
        "accuracy": mean(ok),
        "assignment": mean(ok * 1.0 - (a == teacher[:, None, None, ::-1, None])),
        "logp": mean(ref),
        "old_channel": precon,
        "new_channel": postcon,
        "goal_both": mean(ref - both),
        "sharp": sharp,
        "changed_blur": mean(a != blur),
        "private_room": aware - single,
        "shared_room": single - mean(ref),
        "all_room": aware - mean(ref),
        "any_changes": (a != a[..., :1]).any(-1).mean(-1),
    }
    out = dict(
        names=arms, seeds=seeds, checks={"n": len(events), "worst": float(ck[:, :, 0].max()), "hard": float(ck[:, :, 1].mean())}
    )
    for j, grp in enumerate(["redraw", "visible", "hidden"]):
        select = events[:, 0] == j
        ids = world[select]
        info = out[grp] = dict(n=len(ids), worlds=len(np.unique(ids)))
        for tag, a in q.items():
            raw = a[select]
            u = raw.mean(1)
            delta = u - u[:, arms.index("parallel") : arms.index("parallel") + 1]
            v = estimate(np.column_stack([u, delta]).T, ids)
            info[tag] = {
                arm: dict(value=v[k], difference=v[len(arms) + k], seeds=raw.mean(0)[:, k].tolist()) for k, arm in enumerate(arms)
            }
            if j == 0:
                print(tag, np.round(u.mean(0), 5))
    print(arms)
    (D / f"{src}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    read(sys.argv[1])
