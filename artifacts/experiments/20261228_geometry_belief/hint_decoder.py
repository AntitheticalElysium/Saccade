"""Materialize the signed ridge decoder fitted on all original strict DEV walks.
No access to a new intervention or its score here.
"""

import numpy as np, json, time, sys
from pathlib import Path
from hint_cases import DATA, ROOT
import hint


def fit(k, kind):
    a, b, queries, group = hint.inputs(k, kind)
    norms = []
    for i in range(0, len(a), 16):
        diff = a[i : i + 16].astype("float64") - b[i : i + 16].astype("float64")
        norms.extend(np.linalg.norm(diff, axis=1))
    norms = np.array(norms)
    assert np.all(norms > 1.0e-10)
    gram = np.zeros((len(a), len(a)))
    for off in range(0, a.shape[1], 2048):
        delta = (a[:, off : off + 2048].astype(float) - b[:, off : off + 2048].astype(float)) / norms[:, None]
        gram += delta @ delta.T
    assert np.max(abs(gram.diagonal() - 1)) < 1.0e-9
    _, owner, weight = np.unique(group, return_inverse=True, return_counts=True)
    assert len(weight) == 24
    result = {}
    check = {}
    for frame, q in queries.items():
        kernel = gram * (q @ q.T)
        alpha = np.linalg.solve(kernel + np.diag(weight[owner]), np.ones(len(a)))
        w = np.zeros((a.shape[1], q.shape[1]))
        actual = np.zeros((len(a), q.shape[1]))
        for off in range(0, a.shape[1], 2048):
            delta = (a[:, off : off + 2048].astype(float) - b[:, off : off + 2048].astype(float)) / norms[
                :, None
            ]
            w[off : off + 2048] = delta.T @ (q * alpha[:, None])
            actual += delta @ w[off : off + 2048]
        gap = float(np.max(abs((actual * q).sum(1) - kernel @ alpha)))
        assert gap < 1.0e-10
        check[f"{kind}{k}_{frame}"] = gap
        result[f"{kind}{k}_{frame}"] = w
    print(k, kind, check, flush=True)
    return result, check


if __name__ == "__main__":
    weights = {}
    checks = {}
    for k in (5, 2):
        for h in ("out", "mat"):
            a, b = fit(k, h)
            weights.update(a)
            checks.update(b)
    file = DATA / "ridge.npz"
    with file.with_suffix(".part").open("wb") as f:
        np.savez(f, **weights)
    if file.exists():
        with np.load(file) as before:
            for k, v in weights.items():
                assert np.array_equal(v, before[k])
    file.with_suffix(".part").replace(file)
    (ROOT / "hint_identity.json").write_text(json.dumps(checks, indent=1) + "\n")
