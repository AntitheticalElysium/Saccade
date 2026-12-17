"""NumPy-only verification of the point estimates, disagreement counts and interval endpoints."""

from pathlib import Path
import numpy as np
import json

root = Path(__file__).resolve().parent
x = dict(np.load(root / "paired.npz", allow_pickle=False))
doc = json.loads((root / "results.json").read_text())
assert len(x["ep"]) == doc["n"]
for term in ["ordered", "constant"]:
    assert int((x[term + "_natural"] != x[term + "_attention"]).sum()) == doc["different_labels"][term] == 0
assert not (x["shared"] & ~x["witnessed"]).any()
assert not (x["witnessed"] & x["occlusion"]).any()
assert np.array_equal(x["ordered_softmax"], x["ordered"])
checks = 0
for cohort, stats in doc["results"].items():
    mask = x[cohort]
    ep = x["ep"][mask]
    ids, idx = np.unique(ep, return_inverse=True)
    n = len(ids)
    assert len(ep) == stats["n"] and n == stats["episodes"]
    ref = x["ordered"][mask]
    for name, w in stats["weights"].items():
        np.testing.assert_allclose(x["weight_" + name][mask].mean(), w, rtol=1e-6)
    b = np.random.default_rng(121819).integers(n, size=(4000, n))
    rows = np.bincount((b + np.arange(len(b))[:, None] * n).ravel(), minlength=len(b) * n).reshape(len(b), n)
    den = rows @ np.bincount(idx.ravel())
    mat = []
    for k, z in stats["accuracy"].items():
        a = x[k][mask]
        assert z["rescue"] == np.count_nonzero(a & ~ref) and z["lost"] == np.count_nonzero(ref & ~a)
        np.testing.assert_allclose(a.mean(), z["mean"])
        np.testing.assert_allclose(a.mean() - ref.mean(), z["diff"], atol=1e-12)
        mat.append(np.bincount(idx.ravel(), weights=a * 1 - ref * 1))
        checks += 1
    bd = np.quantile((rows @ np.stack(mat, axis=1)) / den[:, None], [0.025, 0.975], axis=0)
    np.testing.assert_allclose(bd.T, [[z["lo"], z["hi"]] for z in stats["accuracy"].values()])
print(f"Verified {checks} paired comparisons and intervals, attention masses, supports and prediction parity.")
