"""On real mazes, what the arm offers its reader is what the memory-facts test measured (20261223_maze_memory_facts/extract.py): the same
sightings of each cell, the same terms. CPU.      PYTHONPATH=<this folder> python -P test_pairs.py"""
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, space as SP, train as TR

cfg = TR.load_cfg()
mem = M.PlaceMemory(cfg)
eps = {D.episode_fields(e)["episode_id"]: e for e in D.load_split(cfg)["train"]}
cells = np.load(Path.home() / ".cache/saccade_runs/20261223_maze_memory_facts/cells-00020.npz")
mean, std = mem.pair_scale
gap = checked = 0
for m in np.unique(cells["maze"])[:6]:
    e = eps[f"maze-v2:{m // 100}:{m % 100}"]
    c = {k: torch.as_tensor(v) for k, v in D.gather([e], [[(0, 1, t, 1, 1) for t in range(e.T + 1)]], None).items()}
    T = c["position"].shape[1]
    store = mem.store(1, T, "cpu")
    store.append(slice(0, T), torch.zeros(1, T, 81, mem.H * mem.hd), c["position"], c["world"], c["episode"])
    for t in np.unique(cells["t"][cells["maze"] == m])[::4]:
        t = int(t)
        one = torch.tensor([0])
        src, where, spans, pair = store.candidates(one, torch.tensor([t]), c["position"][:, t], c["world"][:, t], c["episode"][:, t], T)
        for i in np.flatnonzero((cells["maze"] == m) & (cells["t"] == t)):
            a, n = spans[int(cells["cell"][i])].tolist()
            f = torch.from_numpy(cells["facts"][i, :cells["count"][i]])
            depth, near, du, dv = f[:, 1], f[:, 2], f[:, 3], f[:, 4]
            want = torch.stack([depth, depth ** 2, near, near ** 2, du ** 2 + dv ** 2, near * depth, f[:, 5], f[:, 6], du, dv], 1)
            mine, rows = (pair[a:a + n] * std + mean), src[a:a + n] // 81
            far = c["position"][0, rows.long(), 12 + 4 * (src[a:a + n] % 81).long() + 3] < 99      # the test left the sky out
            mine, rows = mine[far][-96:], rows[far][-96:]
            assert len(mine) == len(want), (m, t, len(mine), len(want))
            assert torch.allclose((t - rows).float().log(), f[:, 0], atol=1e-5)
            gap, checked = max(gap, float((mine - want).abs().max())), checked + len(want)
print(f"{checked} sightings: the same ones for every cell, and every term within {gap:.1e}")
