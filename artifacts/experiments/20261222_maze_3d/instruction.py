"""Does the model follow the instruction? The judge's saved answers, split by whether the question could arise in the game (RESULTS.md).
The judge asks "had this object been asked for, would touching it pay?" at every touch, also when the body was already against the
object. The game never gets there: the first contact pays and changes the instruction, and a new one skips what is being touched
(memory_maze/maze.py, after_step and _pick_new_target). A fresh contact is one the step before didn't have. No model is run.

    python instruction.py READINGS_FOLDER ...
"""
import sys
from pathlib import Path

import numpy as np

HOME = Path.home() / ".cache/saccade_runs/20261223_maze_judge"
p = np.load(HOME / "panel/dev.npz")
maze, t, asked, n, touched = (p[f"count_{k}"] for k in ("maze", "t", "prompt", "objects", "touched"))
before = np.zeros(len(maze), int)                                        # the objects in contact during the step before, as bits
for m in np.unique(maze):
    g, j = p["mazes"][m]
    bits, on = np.load(HOME / f"raw/raw-{g:05d}.npz")[f"{j}_touched"], maze == m
    before[on] = np.where(t[on] > 0, bits[np.maximum(t[on] - 1, 0)], 0)
hit = touched >= 0
fresh = hit & (before >> np.maximum(touched, 0) & 1 == 0)
others = (np.arange(6) < n[:, None]) & (np.arange(6) != touched[:, None])


def mean(v, on):
    """The mean over the questions, and its 95% interval over whole mazes."""
    ids, inv = np.unique(maze[on], return_inverse=True)
    s, c = np.bincount(inv, v[on]), np.bincount(inv)
    i = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
    return "{:.4f} [{:.4f}, {:.4f}]".format(s.sum() / c.sum(), *np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5]))


for folder in sys.argv[1:]:
    y = np.load(Path(folder) / "answers_dev.npz")["count"]
    right = y[np.arange(len(y)), np.maximum(touched, 0)]
    wrong = np.where(others, y, 0).sum(1) / np.maximum(others.sum(1), 1)
    most = right > np.where(others, y, -1).max(1)
    print(folder)
    for name, on in (("every touch, as the judge asks", hit), ("already against it: can't arise", hit & ~fresh), ("fresh contacts", fresh),
                     ("  the object really asked for", fresh & (touched == asked)), ("  another one really asked for", fresh & (touched != asked))):
        print(f"  {name:34s}{on.sum():6d}   P(reward) asked for it {mean(right, on)}   for another {mean(wrong, on)}   right one pays most {100 * most[on].mean():.1f}%")
    none = ~hit
    print(f"  {'near, nothing touched':34s}{none.sum():6d}   P(reward) for the object really asked for {mean(y[np.arange(len(y)), asked], none)}")
