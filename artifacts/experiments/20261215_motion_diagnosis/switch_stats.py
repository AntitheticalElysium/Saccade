"""Score old and substituted command directions on the exact same alternative outcomes."""

from .metrics import load, read, dump, estimate, eq, DELTA, SEEDS
import numpy as np


def main():
    data = [load(f"switch_{s}") for s in SEEDS]
    x = {k: np.concatenate([v[k] for v in data]) for k in data[0]}
    ep = np.array([r["ep"] for r in read("roots")["roots"]] * 2)
    f = load("facts")
    act = f["pos"][:, :, 0] - f["initial"][:, None]
    goal = np.tile(act, (2, 1, 1))
    i = np.arange(len(ep))
    result = {}
    for pair, (a, b, label) in enumerate(
        [(0, 1, "open_then_block"), (1, 0, "block_then_open"), (0, 2, "open_then_open")]
    ):
        first = goal[i, x["commands"][:, a]]
        last = goal[i, x["commands"][:, b]]
        valid = x["valid"][:, pair]
        assert not eq(first, last)[valid].any()
        trial = DELTA[x["flow"][:, pair]]
        result[label] = {}
        for tag, reference in [("original", first), ("replacement", last)]:
            pred = eq(trial, reference[:, None, None])
            result[label][tag] = {}
            for j, n in enumerate(
                [
                    "none",
                    "belief_only",
                    *[f"layer{k}" for k in range(1, 9)],
                    "through_head",
                    "pass1",
                    "pass2",
                    "pass3",
                ]
            ):
                result[label][tag][n] = [estimate(ep, pred[:, j, t], valid) for t in range(4)]
        print(
            label,
            "follow first by cutoff",
            np.round([v[-1]["mean"] for v in result[label]["original"].values()], 3),
        )
    active = goal[:, 1:5].any(2)
    actual = goal[:, 1:5]
    for k in ("tok", "cls", "step"):
        z = x[k] if k == "step" else DELTA[x[k]]
        hit = eq(z[:, 1:5], actual)
        result[k] = dict(
            exact=estimate(ep, hit),
            blocked=estimate(ep, hit, ~active),
            movement=estimate(ep, hit, active),
            all4=estimate(ep, hit.all(1)),
            quiet=estimate(ep, eq(z[:, [0, 5]], goal[:, [0, 5]])),
        )
        print(k, {k: round(v["mean"], 4) for k, v in result[k].items()})
    dump("switch", result)


if __name__ == "__main__":
    main()
