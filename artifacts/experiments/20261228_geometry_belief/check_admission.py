"""Independent recount on all 96 paired sets and sensitivity to weighting.
Each split is evaluated independently. Losing one maze cannot change selection of its other walks.
"""

from pathlib import Path
import numpy as np, json, sys
from collections import Counter

HOME = Path(__file__).resolve().parent
DATA = HOME / "run" / "world"
SPLIT = [0, 3, 7, 12, 16, 21]
FIELDS = ["code", "code_zero", "rgb", "rgb_zero"]


def read(g, j):
    tags = [
        ("accept", "poor-guarded"),
        ("accept", "poor-bare"),
        ("accept", "clean-guarded"),
        ("frame", "poor-guarded"),
        ("frame", "poor-bare"),
        ("frame", "clean-bare"),
        ("off", "poor"),
    ]
    values = []
    base = {}
    for prefix, arm in tags:
        name = DATA / f"{prefix}-{g}-{j}-{arm}.npz"
        with np.load(name) as f:
            if not values:
                base["t"] = f["t"]
                base["kind"] = f["kind"]
                base["floor"] = f["scores"][:, :, 4]
            else:
                assert np.array_equal(f["t"], base["t"]) and np.array_equal(f["kind"], base["kind"])
                assert np.array_equal(f["scores"][:, :, 4], base["floor"])
            assert np.isfinite(f["scores"]).all()
            values.append(f["scores"].astype("float64"))
    return base["kind"], np.stack(values)


def check(title):
    score = json.loads((HOME / f"admission_{title}.json").read_text())["all"]
    pairs = [(g, j) for g in (2, 3, 4, 5) for j in range(24) if (j in SPLIT) == (title == "first")]
    panel = [read(g, j) for g, j in pairs]
    out = {"walks": len(pairs)}
    for name, select in [("return", 4), ("recent", 2), ("all", None)]:
        masks = [kind == select if select is not None else kind >= 0 for kind, _ in panel]
        total = np.stack([z[:, mask].sum(1) for mask, (_, z) in zip(masks, panel)])
        counts = np.array([mask.sum() for mask in masks])
        assert counts.sum() == score[name]["cells"]
        item = out[name] = {"n": int(counts.sum())}
        for metric, k in zip(FIELDS, range(4)):
            q = item[metric] = {}
            for which, left, right in [
                ("vs_declining", 0, 6),
                ("vs_guarded", 0, 3),
                ("vs_weighted_filed", 0, 1),
                ("file_effect", 1, 4),
                ("health", 2, 5),
            ]:
                a = total[:, left, k]
                b = total[:, right, k]
                effect = a.sum() / b.sum() - 1
                assert abs(effect - score[name][metric][which][0]) < 1.0e-10
                ok = counts > 0
                jack = (a.sum() - a[ok]) / (b.sum() - b[ok]) - 1
                eq = (a[ok] / counts[ok]).mean() / (b[ok] / counts[ok]).mean() - 1
                q[which] = dict(
                    pooled=float(effect),
                    count=int(ok.sum()),
                    equal_walk=float(eq),
                    median=float(np.median(a[ok] / b[ok] - 1)),
                    improved=int((a < b).sum()),
                    leave_one_out=[float(jack.min()), float(jack.max())],
                )
    print(title, out["return"]["code"], flush=True)
    return out


if __name__ == "__main__":
    for label in sys.argv[1:]:
        assert label in ("first", "other")
        doc = check(label)
        (HOME / f"admission_audit_{label}.json").write_text(json.dumps(doc, indent=1) + "\n")
