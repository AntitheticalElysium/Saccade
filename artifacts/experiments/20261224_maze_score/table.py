"""The scripted players' scores and the teacher's, pooled over the runs. -> table.txt
    python table.py"""
import json
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache/saccade_runs"
NAMES = {"knows": "knows the whole maze", "all": "remembers all it has seen", "('all', 64)": "  things: all; walls: 64 steps", "256": "remembers 256 steps", "64": "remembers 64 steps", "0": "sees only the present"}
for size in (9, 15):
    s = {}
    for p in sorted(CACHE.glob(f"20261224_maze_score/{size}-*.json")) + sorted(CACHE.glob(f"20261224_maze_score/split{size}-*.json")):
        for k, v in json.loads(p.read_text()).items():
            s.setdefault(k, []).extend(v)
    s["teacher"] = [r for p in sorted(CACHE.glob(f"20261224_maze_teacher/score{size}-*.json")) for r in json.loads(p.read_text())]
    print(f"{size} x {size}, the same mazes for every player")
    for k, name in {**NAMES, "teacher": "the teacher"}.items():
        if k not in s:
            continue
        x = np.array(s[k])
        draw = np.random.default_rng(0).integers(len(x), size=(10000, len(x)))
        ci = lambda v: "{:5.1f} [{:.1f}, {:.1f}]".format(v.mean(), *np.percentile(v[draw].mean(1), [2.5, 97.5]))
        print(f"  {name:32s}{ci(x[:, 0])}  worst {x[:, 0].min():3.0f}   first 1,000 steps {ci(x[:, 1] if size == 15 else x[:, 0])}   {len(x)} mazes")
