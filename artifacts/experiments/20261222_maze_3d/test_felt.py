"""What the agent feels beside the picture, from the store to the loader and the movement head. CPU.
    PYTHONPATH=<this folder> python -P test_felt.py"""
from pathlib import Path

import numpy as np
import torch

import convert as C
from saccade import data as D, model as M, train as TR

cfg = TR.load_cfg()
eps = D.load_split(cfg)["dev"]
for i in (0, 25, 95):
    e = eps[i]
    raw = np.load(C.RAW / f"raw-{int(D.episode_fields(e)['episode_id'].split(':')[1]):05d}.npz")
    j = D.episode_fields(e)["episode_id"].split(":")[2]
    at = [40, 41, 42, 43, 700, 701]
    c = D.gather([e], [[(0, 1, t, 1, 1) for t in range(1001)]], None)
    yaw = np.arctan2(-raw[f"{j}_rot"][:, 5], -raw[f"{j}_rot"][:, 2])
    turn = (np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi
    step = np.linalg.norm(np.diff(raw[f"{j}_cam"][:, :2], axis=0), axis=1)
    felt = c["felt"][0]
    assert np.allclose(felt[1:, 2], turn, atol=1e-5) and np.allclose(np.linalg.norm(felt[1:, :2], axis=1), step, atol=1e-5) and not felt[0, :3].any()
    assert np.array_equal(felt[:, 3:], raw[f"{j}_colours"][raw[f"{j}_goal"]])
    changes, paid = np.flatnonzero((np.diff(felt[:, 3:], axis=0) != 0).any(1)), np.flatnonzero(c["reward"][0, 1:] > 0)
    assert np.array_equal(changes, paid), "the instruction changes with the reward, in the same frame"
    print("maze", i, "motion and instruction as recorded;", len(paid), "rewards, each with its new instruction")
torch.manual_seed(0)
h = M.Movement(cfg, M.NT + cfg["denoiser"]["memory_tokens"])
tok, act = torch.randn(64, M.NT + cfg["denoiser"]["memory_tokens"], cfg["denoiser"]["width"]), torch.randint(0, 6, (64,))
last, now = torch.rand(64, 3) * h.width * h.bins + h.lo, torch.rand(64, 3) * h.width * h.bins + h.lo
a, b = h(tok, act, last, now), h(tok, act, last.flip(0), now)
assert a.shape == (64,) and not torch.allclose(a, b)
bins = ((now - h.lo) / h.width).floor().long().clamp(0, h.bins - 1)
slow = -sum(torch.log_softmax(h.logits(h.features(tok, act, last), i, now[:, :i]), -1)[torch.arange(64), bins[:, i]] for i in range(3))
assert torch.allclose(a, slow, atol=1e-5)
x = h.sample(tok, act, last, torch.Generator().manual_seed(0))
assert ((x >= h.lo) & (x <= h.lo + h.width * h.bins)).all()
print("the movement head uses the last motion, and draws within its range")
