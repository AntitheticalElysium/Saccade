"""What changes the uncertainty read? Between views and between two sensors.
These are descriptive comparisons. The sensor strength is never a fitting label.
"""

import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).parent.resolve()


def area(a, b):
    val = np.concatenate([a, b])
    r = rankdata(val)
    return float((r[len(a) :].mean() - (len(b) + 1) / 2) / len(a))


def describe(label="adapt", path=HERE / "run"):
    x, y = [
        np.log(np.load(path / (label + "-" + s + ".npz"))["factor"][:, 1:].astype(np.float64))
        for s in ("clean", "intact")
    ]
    rows = []
    for j in range(2):
        a, b = x[..., j], y[..., j]
        rank = rankdata(a, axis=None)
        noisy = rankdata(b, axis=None)
        rows.append(
            dict(
                average=np.exp([a.mean(), b.mean()]).tolist(),
                same_by_frame=np.corrcoef(a.ravel(), b.ravel())[0, 1],
                ranks=np.corrcoef(rank, noisy)[0, 1],
                within_pair=float(np.mean(b > a) + 0.5 * np.mean(b == a)),
                average_abs=float(np.abs(b - a).mean()),
                total_std=float(np.std(a)),
                by_maze=area(a.mean(1), b.mean(1)),
                single=area(a.ravel(), b.ravel()),
            )
        )
    print(rows)
    dst = "separation" if label == "adapt" else "separation_" + label
    (HERE / (dst + ".json")).write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    import sys

    describe(*sys.argv[1:])
