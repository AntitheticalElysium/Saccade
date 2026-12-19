"""Descriptive influence of leaving a world out, and the sign across both Monte Carlo draws."""

from fresh import ROOT
import numpy as np
import json

f = np.load(ROOT / "paired.npz")
s = f["sites"]
z = f["score"].astype(float)
out = {}
for label, tags, k in [
    ("returns", ["return", "cross"], 1),
    ("change", ["change"], 1),
    ("delayed", ["32", "64", "128"], 0),
]:
    idx = np.flatnonzero(np.isin(s["tag"], tags))
    w = s["w"][idx]
    for arm, a, b in [("actual", 0, 1), ("forced", 4, 5), ("focus_target", 4, 10), ("focusA", 0, 2)]:
        if not k and arm != "actual":
            continue
        eff = z[idx, :, b, k] - z[idx, :, a, k]
        m = eff.mean(1)
        j = np.argmax(abs(m))
        loo = np.array([m[w != v].mean() for v in np.unique(w)])
        out[label + "_" + arm] = dict(
            mean=m.mean(),
            median=np.median(m),
            draw=eff.mean(0).tolist(),
            extreme_world=int(w[j]),
            extreme=m[j],
            loo_range=[loo.min(), loo.max()],
            positive=int((m > 0).sum()),
            tie=int((m == 0).sum()),
            negative=int((m < 0).sum()),
        )
(ROOT / "leverage.json").write_text(json.dumps(out, indent=1) + "\n")
