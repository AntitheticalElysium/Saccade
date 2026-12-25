"""The arm's network before any training, its gates opened by a little noise so that every path is walked: what any reading must not mistake for
learning.      PYTHONPATH=<this folder> python -P untrained.py OUT.pt"""
import sys

import torch

from saccade import model as M, train as TR

torch.manual_seed(0)
cfg = TR.load_cfg()
model = M.M0(cfg)
with torch.no_grad():
    for p in model.parameters():
        p.add_(torch.randn_like(p) * 0.03)
torch.save({"cfg": cfg, "model": model.state_dict()}, sys.argv[1])
