"""Use the archived pilot interfaces and immutable checkpoint, never the live run."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVIEW = HERE.parent / "20261226_memory_review"
FAST = HERE.parent / "20261226_query_speed"
A = HERE.parent / "20261225_grown_together"
sys.path.insert(0, str(FAST))
from base import MO, M, AS, TR, D, WORLD, MAZE, torch, BASE
import exam as E, judge as J, numpy as np
import torch.nn.functional as F

__all__ = ["MO", "M", "AS", "TR", "D", "WORLD", "MAZE", "torch", "BASE", "E", "J", "np", "F"]


def frozen(device):
    ck = torch.load(BASE / "ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    net = M.M0(cfg).eval().requires_grad_(False)
    net.load_state_dict(ck["model"])
    return net.to(device), cfg, ck
