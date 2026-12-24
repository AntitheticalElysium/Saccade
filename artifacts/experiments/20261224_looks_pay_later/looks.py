"""The random looks the judge's mazes were read with (20261222_maze_3d/answers.py, encode), drawn again. -> OUT/looks.npz
    cd <repository>; PYTHONPATH=artifacts/experiments/20261222_maze_3d python -P artifacts/experiments/20261224_looks_pay_later/looks.py"""
from pathlib import Path

import numpy as np

from saccade import data as D, train as TR

CACHE = Path.home() / ".cache/saccade_runs"
OUT = CACHE / "20261224_looks_pay_later"
OUT.mkdir(exist_ok=True)
episodes = {D.episode_fields(e)["episode_id"]: e for e in D.load_split(TR.load_cfg())["dev"]}
looks = []
for g, j in np.load(CACHE / "20261223_maze_judge/panel/dev.npz")["mazes"]:
    e = episodes[f"maze-v2:{g}:{j}"]
    rng = np.random.default_rng([0, e.shard, e.slot])
    looks.append(np.array([D.fixation_prior(rng, ()) for _ in range(e.T + 1)]))
np.savez(OUT / "looks.npz", looks=np.stack(looks))
