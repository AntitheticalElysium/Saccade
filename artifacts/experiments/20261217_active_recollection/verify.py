"""Independent arithmetic check. No project imports, model, GPU or external data needed."""

from pathlib import Path
import json
import hashlib
import numpy as np


def verify():
    root = Path(__file__).resolve().parent
    path = root / "paired.npz"
    rows = np.load(path, allow_pickle=False)
    cache = {}

    def draw(n, ratio):
        key = (n, ratio)
        if key not in cache:
            z = np.random.default_rng(1702 if ratio else 15121).integers(0, n, (4000 if ratio else 2000, n))
            w = np.bincount((z + np.arange(len(z))[:, None] * n).ravel(), minlength=len(z) * n)
            cache[key] = w.reshape(len(z), n).astype(np.float64)
        return cache[key]

    count = 0
    notes = []
    for field in rows.files:
        group, *route = field.split("/")
        src = json.loads((root / (group + ".json")).read_text())
        for part in route:
            src = src[part]
        ep, n, a, b = rows[field].T
        assert len(np.unique(ep)) == len(ep) and n.sum() > 0 and np.isfinite(rows[field]).all()

        def check(v, u):
            np.testing.assert_allclose(v, u, atol=2e-7, rtol=1e-6, err_msg=field)

        ratio = group == "independent_g1"
        w = draw(len(n), ratio)
        if ratio:
            check(a.sum() / b.sum() - 1, src["delta"])
            samples = (w @ a) / (w @ b) - 1
        else:
            check(n.sum(), src["n"])
            check((n > 0).sum(), src["episodes"] if "episodes" in src else src["games"])
            check(a.sum() / n.sum(), src["mean"])
            if "reference" in src:
                check(b.sum() / n.sum(), src["reference"])
                check((a - b).sum() / n.sum(), src["difference"])
            den = w @ n
            samples = (w @ (a - b))[den > 0] / den[den > 0]
        check(np.quantile(samples, [0.025, 0.975]), src["ci95"])
        count += 1
        notes.append(group)
    result = {
        "checked_paired_comparisons": count,
        "reports": len(set(notes)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(result)
    return result


if __name__ == "__main__":
    print("Checking point estimates, supports, reference values and clustered confidence intervals.")
    verify()
