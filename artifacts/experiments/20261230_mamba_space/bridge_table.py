"""Arrange the four already-graded cells into their planned paired contrasts. Reads saved scores only."""

import json
import numpy as np
from score30_base import HERE, write, sha
from score29 import boots, ci, result

ARMS = ("restart-reset", "bridge-first", "bridge-lesson", "bridge-together")
MEASURES = (
    "full:error256",
    "raw:error256",
    "full:hit",
    "file:hit",
    "default:return",
    "weight:return",
    "default:ordinary",
    "reward",
    "distinct:full_later",
    "distinct:full_gone",
    "distinct:full_ray_later",
    "distinct:full_ray_gone",
)
PAIRS = {
    "loss_at_fourth": (2, 0),
    "loss_at_first": (3, 1),
    "earlier_all": (1, 0),
    "earlier_movement": (3, 2),
}


def reduce(mode):
    grading = {}
    digests = {}
    records = []
    for label in ARMS:
        key = f"dev-{label}-{mode}"
        doc = json.loads((HERE / (key + ".json")).read_text())["header"]
        grading[label] = doc["trajectory"]
        digests[label] = doc["source"]["checkpoint"]
        with np.load(HERE / "run" / (key + ".npz")) as a:
            records.append({k: a[k].copy() for k in MEASURES})
    assert len(set(grading.values())) == 1
    for name in ("lesson", "together"):
        receipt = json.loads((HERE / ("branch_" + name + ".json")).read_text())
        assert (
            receipt["updates"] == 1800
            and receipt["checkpoint"] == digests["bridge-" + name]
        )
        assert receipt["program"] == sha(HERE / "zero30.py")
    out = {}
    for m in MEASURES:
        cells = [a[m] for a in records]
        assert all(np.array_equal(a[:, 0], cells[0][:, 0]) for a in cells)
        y = np.stack([a[:, 1] for a in cells])
        n = cells[0][:, 0]
        assert len(n) == 96 and n.sum() > 0
        # Difference in the effect of restricting credit when the input moves from fourth to first.
        diff = (y[3] - y[1]) - (y[2] - y[0])
        ok = n > 0
        draws = boots(int(ok.sum()))
        delta = [float(diff.sum() / n.sum()), *ci((draws @ diff[ok]) / (draws @ n[ok]))]
        out[m] = dict(
            values=dict(zip(ARMS, y.sum(1) / n.sum())),
            contrasts={s: result(cells[i], cells[j]) for s, (i, j) in PAIRS.items()},
            interaction=delta,
            count=int(n.sum()),
        )
    print(
        mode,
        [
            (k, np.array(out[k]["interaction"]).round(5))
            for k in ("full:error256", "full:hit")
        ],
        flush=True,
    )
    return dict(scores=out, trajectory=grading[ARMS[0]], checkpoints=digests)


if __name__ == "__main__":
    write(
        "last_comparison",
        dict(
            measurements={m: reduce(m) for m in ("good", "poor", "clean")},
            source=sha(__file__),
        ),
    )
