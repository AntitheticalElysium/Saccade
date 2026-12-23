"""What does the surprise memory know about a world? What borrowing another world's costs, against how far the two worlds' rules and players differ.
    python rules.py        # CPU, from the repository root, after confirm.py"""
from pathlib import Path

import numpy as np

OUT, LABELS = Path.home() / ".cache/saccade_runs/20261223_writer_credit", Path("artifacts/craftax_persistent_v1/labels")
z = [np.load(LABELS / f"batch-{g:06d}.npz") for g in range(89, 95)]
rules, noise = (np.concatenate([q[k][q["ep_life"] == 0] for q in z]).astype(float) for k in ("ep_laws", "ep_eps"))
g = np.load(OUT / "confirm-surprise_about_the_outcome_alone.npz")
cost = 1000 * (g["reward, another's"] - g["reward, own"])[:, 1265:2481].mean(1)                    # the lender is the world before it
d = np.c_[np.abs(np.log(rules / np.roll(rules, 1, 0))), np.abs(noise - np.roll(noise, 1))]
x, rng = np.c_[np.ones(len(d)), (d - d.mean(0)) / d.std(0)], np.random.default_rng(0)
fit = lambda i: np.linalg.lstsq(x[i], cost[i], rcond=None)[0]
b, (lo, hi) = fit(slice(None)), np.percentile([fit(i) for i in rng.integers(len(x), size=(2000, len(x)))], [2.5, 97.5], 0)
print(f"borrowing costs {cost.mean():.1f} on average; per standard deviation of the difference in:")
for n, *q in zip([*z[0]["laws"], "player noise"], b[1:], lo[1:], hi[1:]):
    print(f"  {n:16s} {q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}]")
