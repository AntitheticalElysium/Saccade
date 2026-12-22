"""Reads the fits: each planned comparison, by group of cells, with intervals over the test mazes. -> results.json and a table"""
import json

import numpy as np

from extract import JUST, MIDDLE, OUT, RETURN
from fit import ARMS, load, TEST

d = load(TEST)
maze, label, angle = d["maze"], d["label"], d["angle"]
runs = {a: [np.load(OUT / f"errors-{a.replace(' ', '_')}-{s}.npz") for s in range(3)] for a in ARMS}
err, base = {a: np.mean([r["error"] for r in v], 0) for a, v in runs.items()}, runs["arm"][0]["base"]
ids, inv = np.unique(maze, return_inverse=True)
draw = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))


def share(v, m):
    """The mean of v over the cells m, as points of the mean picture's error there."""
    s, b = np.bincount(inv[m], v[m], len(ids)), np.bincount(inv[m], base[m], len(ids))
    return [round(100 * float(x), 2) for x in (s.sum() / b.sum(), *np.percentile(s[draw].sum(1) / b[draw].sum(1), [2.5, 97.5]))]


long = label == RETURN
groups = {"long returns": long, "  a similar view exists (within 30 degrees)": long & (angle < 30), "  other directions only": long & (angle >= 30),
          "out of view for 9 to 64 steps": label == MIDDLE, "in view within 8 steps": label == JUST}
pairs = [("direction", "arm", "Direction: against the reader without it"), ("direction", "direction shuffled", "Direction: against the same numbers, shuffled"),
         ("carried", "direction", "Carrying: against copying"), ("carried", "carried wrongly", "Carrying: against another cell's shift and scale"), ("carried each", "carried", "Carrying each sighting, against once after pooling")]
out = {g: {"cells": int(m.sum()), "mazes": int(len(np.unique(maze[m]))), "recalled": {a: round(100 - 100 * float(err[a][m].sum() / base[m].sum()), 1) for a in ARMS},
           "gains": {name: share(err[q] - err[p], m) for p, q, name in pairs}} for g, m in groups.items()}
json.dump(out, open("results.json", "w"), indent=1)
for g, r in out.items():
    print(f"\n{g}: {r['cells']} cells in {r['mazes']} mazes. Recalled, of the variation: " + ", ".join(f"{a} {v}%" for a, v in r["recalled"].items()))
    for name, v in r["gains"].items():
        print(f"    {name:52s} {v[0]:+6.2f} points [{v[1]:+.2f}, {v[2]:+.2f}]")
print("\nper seed, long returns, gain of direction and of carrying:", [(round(100 * float((runs["arm"][s]["error"] - runs["direction"][s]["error"])[long].sum() / base[long].sum()), 2),
      round(100 * float((runs["direction"][s]["error"] - runs["carried"][s]["error"])[long].sum() / base[long].sum()), 2)) for s in range(3)])
