"""Rescore every interval and effect without model code or the original checkpoint."""

from pathlib import Path
import numpy as np
import json

root = Path(__file__).resolve().parent
d = dict(np.load(root / "paired.npz"))
arms = d["arms"].tolist()
doc = json.loads((root / "results.json").read_text())
indices = {
    "transfer": (2, 1),
    "direct": (9, 8),
    "supplied_write": (6, 5),
    "present_vs_absent": (0, 3),
    "supplied_present_vs_absent": (4, 7),
    "old_vs_empty": (1, 3),
    "updated_vs_empty": (2, 3),
    "supplied_old_vs_empty": (5, 7),
    "supplied_updated_vs_empty": (6, 7),
}
n = 0
for side, tag in enumerate(["original", "separate"]):
    main = d["second"] == side
    for name, m in dict(
        all=main,
        aligned_b=d["available"] > 0,
        no_aligned_b=d["available"] == 0,
        readable=(d["probe_source"] == d["truth"]) & (d["probe_target"] == d["truth"]),
        delay_64=d["t"] - d["s"] <= 64,
        delay_long=d["t"] - d["s"] > 64,
        used=d["alpha"] > 0,
    ).items():
        sel = m & main
        node = doc[tag] if name == "all" else doc[tag + "_strata"][name]
        if not sel.any():
            assert node == {}
            continue
        ep = d["e"][sel]
        uid = np.unique(ep)
        assert node["n"] == len(ep) and node["games"] == len(uid)
        convert = np.array([ep == u for u in uid], float)
        bs = np.random.default_rng(18260318).multinomial(
            len(uid), np.ones(len(uid)) / len(uid), size=10000 if name == "all" else 3000
        )
        matrix = bs @ convert
        matrix /= matrix.sum(1, keepdims=True)
        vals = []
        bounds = []
        for k in ["hit", "old_hit", "mse", "soft"]:
            x = d[k][sel].astype(float)
            if k in ["hit", "old_hit"]:
                y = d["truth" if k == "hit" else "old"][sel, None, None]
                np.testing.assert_array_equal(x, (d["hard"][sel] == y).mean(2))
            for p, stats in node[k]["pairs"].items():
                i, j = indices[p]
                diff = x[:, i] - x[:, j]
                np.testing.assert_allclose(diff.mean(), stats["diff"])
                if k == "hit":
                    assert stats["rescued"] - stats["lost"] == round(diff.sum() * 16)
                vals.append(diff)
                bounds.append(stats["ci"])
                n += 1
        qs = np.quantile(matrix @ np.array(vals).T, [0.025, 0.975], axis=0)
        np.testing.assert_allclose(qs.T, bounds, atol=1e-10)
print("verified", n, "contrasts and intervals")
if (root / "run/smoke.npz").exists():
    s = np.load(root / "run/smoke.npz")
    idx = [np.nonzero(d["j"] == j)[0][0] for j in s["j"]]
    print(
        "Smoke vs full run, different predicted classes:",
        int((s["hard"] != d["hard"][idx]).sum()),
        "of",
        s["hard"].size,
    )
