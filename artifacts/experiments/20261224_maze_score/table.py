"""The scripted players' scores, pooled over the runs of players.py. -> table.txt
    python table.py"""
import json
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/saccade_runs/20261224_maze_score"
NAMES = {"knows": "knows the whole maze", "all": "remembers all it has seen", "256": "remembers 256 steps", "64": "remembers 64 steps", "0": "sees only the present"}
for size in (9, 15):
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{size}-*.json"))]
    s = {k: np.concatenate([r[k] for r in runs]) for k in NAMES}
    n = len(s["all"])
    draw = np.random.default_rng(0).integers(n, size=(10000, n))
    ci = lambda x: "{:5.1f} [{:.1f}, {:.1f}]".format(x.mean(), *np.percentile(x[draw].mean(1), [2.5, 97.5]))
    print(f"{size} x {size}: {n} mazes, the same for every player")
    for k, name in NAMES.items():
        print(f"  {name:28s}{ci(s[k][:, 0])}   first 1,000 steps {ci(s[k][:, 1] if size == 15 else s[k][:, 0])}   less than all it has seen {ci(s['all'][:, 0] - s[k][:, 0])}")
