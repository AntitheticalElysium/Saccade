"""Paired fresh Classic starts. One independent bootstrap unit per start."""

import sys, json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261226_memory_review"))
from paired import estimate


def stats(x):
    mask = x["valid"]
    np.testing.assert_array_equal(mask[:, 1:], np.cumsum(x["done"], axis=1)[:, :-1] == 0)
    assert np.all(mask[:, 0]) and np.isfinite(x["reward"]).all()
    return dict(
        reward=(mask * x["reward"]).sum(1),
        survival=mask.sum(1),
        died=(mask & x["done"]).any(1).astype(float),
        unlocks=(x["ach"] & mask[..., None]).any(1).sum(1),
        moved=((x["move"] != 0).any(2) & mask).sum(1),
        sleep=((x["action"] == 6) & mask).sum(1),
    )


def report(tag, batches=1, n=16, roles="matched"):
    samples = ["packed_predictive", "carry_predictive", "split_predictive", "late_predictive"]
    if roles == "feedback":
        samples = ["carry_predictive", "carry_image", "carry_belief", "carry_intent"]
    elif roles == "carry":
        samples = ["carry_predictive"]
    elif roles != "matched":
        raise ValueError()
    runs = HERE / "run" / tag / f"classic_{n}"
    base = json.loads((HERE / f"classic_fixture_{n}.json").read_text())
    assert base["group"] == n
    anchor = set()
    keys = range(batches)
    results = {}
    tape = {}
    for arm in samples:
        data = []
        for i in keys:
            with np.load(runs / f"{arm}_{i}.npz") as block:
                v = dict(block)
            anchor.add(str(v["parent"]))
            assert int(v["seed"]) == i and v["reward"].shape == (n, 256)
            data.append(stats(v))
            g = v["gaze"][:, 0]
            if i in tape:
                np.testing.assert_array_equal(g, tape[i])
            tape[i] = g
        results[arm] = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    assert len(anchor) == 1
    assert batches <= len(base["random"])
    results["random"] = {k: np.concatenate([base["random"][str(i)][k] for i in keys]) for k in data[0]}
    pairs = [(a, "random") for a in samples]
    if roles == "matched":
        pairs.extend([(samples[1], samples[0]), (samples[2], samples[3]), (samples[2], samples[0])])
    if roles == "feedback":
        pairs.extend([(samples[-1], r) for r in samples[:3]])
    x = np.arange(batches * n)

    def measures(r):
        return dict(zip(r, estimate(list(r.values()), x)))

    out = dict(
        starts=len(x),
        parent=anchor.pop(),
        arm={k: measures(q) for k, q in results.items()},
        paired={},
        by_start=results,
    )
    for a, b in pairs:
        diff = {k: results[a][k] - results[b][k] for k in results[a]}
        out["paired"][a + "_minus_" + b] = measures(diff)
    for k, u in out["arm"].items():
        print(k, np.round(u["reward"], 3))
    for k, u in out["paired"].items():
        print(k, np.round(u["reward"], 3))
    (HERE / f"{tag}_{roles}_{len(x)}_live.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
