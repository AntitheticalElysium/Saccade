"""What each learned question looks at, when nobody assigned it (from judge.py's attention).    python questions.py ARM-SEED [...]
Moments where the thing asked for was noticed before, hasn't been in view for 64 steps, and another thing is known too."""
import sys
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/saccade_runs/20261225_free_questions"
MASS, GOAL, OTHER, THING, FAR, AHEAD, LEFT, AGE, HIGH, NEAR = range(10)
for name in sys.argv[1:]:
    z = np.load(OUT / f"{name}-judge.npz")
    a, b, even = z["asked"].astype(np.float64), z["swapped"].astype(np.float64), z["even"].mean(0)
    print(f"{name}: {len(a)} moments. If every patch were looked at equally: {100 * even[GOAL]:.1f}% on the thing asked for, {100 * even[THING]:.1f}% on any thing, {even[FAR]:.1f} m away, {100 * even[NEAR]:.0f}% within 4 m")
    m, s = a.mean(0), b.mean(0)                                          # [rounds, heads, tokens, facts]
    share = lambda q, k: q[..., k] / np.maximum(q[..., MASS], 1e-9)
    for r in range(m.shape[0]):
        q, w = m[r].reshape(-1, 10), s[r].reshape(-1, 10)
        on = share(q, GOAL)
        top = np.argsort(-on)[:3]
        print(f"  round {r + 1}: the 32 questions put {100 * on.mean():4.1f}% on the thing asked for; the best three {', '.join(f'{100 * on[i]:.0f}%' for i in top)}"
              f" (asked for another thing: {', '.join(f'{100 * share(w, GOAL)[i]:.0f}% on it, {100 * share(w, OTHER)[i]:.0f}% on the new one' for i in top[:1])});"
              f" within 4 m of the body: {(share(q, NEAR) > 0.8).sum()} questions; answer 'nothing' mostly: {(q[:, MASS] < 0.5).sum()}")
        far, ahead, left, age = share(q, FAR), share(q, AHEAD), share(q, LEFT), share(q, AGE)
        print(f"           mean distance {np.sort(far)[[0, 8, 16, 24, 31]].round(1)} m; ahead {np.sort(ahead)[[0, 8, 16, 24, 31]].round(1)}; left {np.sort(left)[[0, 8, 16, 24, 31]].round(1)}; age {np.exp(np.sort(age)[[0, 8, 16, 24, 31]]).round(0)} steps")
