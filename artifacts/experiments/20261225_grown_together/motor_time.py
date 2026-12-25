"""How long the pilot motor's own part of an update takes (forward and back, its questions included), apart from the world's pass and the eye's looks: 1,024 lessons, as in training.

    PYTHONPATH=../20261224_maze_motor:../20261222_maze_3d MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../../.venv/bin/python -P motor_time.py
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import lessons as L
import train as T
from motor import Motor
from world import DEV, World

cfg = yaml.safe_load((Path(T.__file__).parent / "motor.yaml").read_text())
torch.manual_seed(0)
world = World(cfg["world"]["checkpoint"], 0)
motor, ck = Motor(cfg, world.cfg).to(DEV), torch.load(L.OUT / "first/ckpt.pt", map_location="cpu", weights_only=False)["motor"]
motor.load_state_dict({k: ck[k] if k in ck and ck[k].shape == v.shape else v for k, v in motor.state_dict().items()})      # (the pilot's tokens shared one view: its shapes differ there)
games, facts = L.recorded(world.cfg, "monitor")
streams, state, past, rows = L.Lessons(games, facts, 16, world.P, 0, spread=.5), world.begin(16, 1001 + 128), {}, []


def tick():
    torch.cuda.synchronize()
    return time.time()


for _ in range(12):
    c, spent = T.tensors(streams.next(64)), [0., 0.]
    a, parts = tick(), world.lessons(c, state, 2)
    for i, few, seen, store in parts:
        b = tick()
        logits, _, past[i] = motor(seen, store, T.goals(world, few, cfg["motor"]["goal_depths"]), past.get(i))
        F.cross_entropy(logits.flatten(0, 1), few["teach"][:, world.P:].flatten(), ignore_index=L.NONE, reduction="sum").backward()
        e = tick()
        spent[0] += b - a
        spent[1] += e - b
        a = e
    look = iter(c["fixation"][:, -world.P:].tolist())
    streams.hist = [[(*r[:3], *xy) for r, xy in zip(h, next(look), strict=True)] for h in streams.hist]
    motor.zero_grad(set_to_none=True)
    rows.append(spent)
rows = np.array(rows[4:])                                                # (the first ones warm up)
print(f"per 1,024 lessons: the frozen world and its eye {rows[:, 0].mean():.2f} s, the motor {rows[:, 1].mean():.2f} s; at most {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
