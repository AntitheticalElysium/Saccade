"""The motors side by side on the same moments, from judge.py.    python compare.py      # -> compare.txt"""
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/saccade_runs/20261225_free_questions"
ARMS = {"present-0": "present only", "experience-0": "free, parts mixed", "mine-0": "my two questions", "parts-0": "free, look with look", "every-0": "free, every part with itself"}
X = {k: np.load(OUT / f"{k}-judge.npz")["rows"].T for k in ARMS if (OUT / f"{k}-judge.npz").exists()}
m, t, goal, seen, full, things, layout, new, seen_new = X["parts-0"][:9]
ok, known = full < 6, seen == 1
thing = ok & known & (things != full) & (things < 6)
PANELS = {"needs the thing": thing, "needs the layout": ok & known & (layout != full) & (layout < 6), "explores": ok & ~known, "all lessons": ok, "asked for another thing": thing & (seen_new == 1) & (new < 6) & (new != full)}
draw = np.random.default_rng(0).integers(120, size=(4000, 120))


def rate(hit, on):
    n, s = (np.bincount(m[on].astype(int), w, minlength=120) for w in (None, hit[on] * 1.))
    return s.sum() / n.sum(), s[draw].sum(1) / n[draw].sum(1)


print(f"{'like the teacher, %':26s}" + "".join(f"{ARMS[k]:>30s}" for k in X))
for name, on in PANELS.items():
    r = {k: rate((x[10] == new) if "another" in name else (x[9] == full), on) for k, x in X.items()}
    print(f"{name:26s}" + "".join(f"{100 * a:14.1f} [{100 * np.percentile(b, 2.5):.0f}, {100 * np.percentile(b, 97.5):.0f}]".rjust(30) for a, b in r.values()) + f"   {int(on.sum())} moments")
    for a, b in (("parts-0", "mine-0"), ("every-0", "parts-0")):
        if a in r and b in r:
            d = r[a][1] - r[b][1]
            print(f"    {ARMS[a]} minus {ARMS[b]}: {100 * (r[a][0] - r[b][0]):+.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]")
print("memory cut to 64 steps, needs the thing: " + ", ".join(f"{ARMS[k]} {100 * rate(x[11] == full, thing)[0]:.0f}" for k, x in X.items()))
print("nats per command: " + ", ".join(f"{ARMS[k]} {-x[12][ok].mean():.3f}" for k, x in X.items()))
