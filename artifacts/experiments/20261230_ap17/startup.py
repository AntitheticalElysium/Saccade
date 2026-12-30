"""Import the pinned AP1.6 Memory Maze build first. All changes are process local."""
import sys, hashlib, inspect, json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
EX = HERE.parent
ROOT = HERE.parents[2]
PARENT = EX/"20261227_ap16_mazes"
CLOCK = EX/"20261228_maze_clock"
sys.path[:0] = [str(PARENT), str(CLOCK)]
import base as B
from base import torch, TR, M, D, AS
import numpy as np
from saccade import gaze_rollout as GR, gaze_credit as GC, space as SP
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from variants import replacement
assert Path(M.__file__).resolve().parent == PARENT/"arm/maze/saccade"
GPU = torch.cuda.is_available()
DEV = torch.device("cuda" if GPU else "cpu")
T, P, CAP = 64, 8, 1001
if GPU:
    from validated import chosen
else:
    sys.path.append(str(EX/"20261223_writer_review"))
    from cpu import cpu


@contextmanager
def runtime():
    if GPU:
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(.86)
        with chosen():
            yield
    else:
        text = inspect.getsource(cpu).replace(".bfloat16().float()", ".float()").replace("(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))")
        names = dict(cpu.__globals__)
        exec(text,names)
        with patch.object(M.FunctionalMamba3,"forward",names["cpu"]):
            yield


def cfg17():
    cfg = B.configuration()
    cfg["implementation"].update(arm=HERE.name, cut=T, pilot_updates=2500)
    cfg["p1"]["out_dir"] = str(RUN)
    cfg["data"]["accumulate_at_64"] = 8
    cfg["memory"]["asking"]["late"] = {}
    cfg["ap17"] = dict(
        sampled_cells="all", old_frames=128, per_frame=10, eye_cells=512,
        spatial_weight=0.18, head_scale=3., instrument_seed=7711,
        references=14, eye_interval=4096, eye_start=786432, eye_sites=16)
    return cfg


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name, data, where=HERE):
    p = where / (name+".json")
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.tolist())+"\n")
    tmp.replace(p)


def same(t):
    return torch.autocast(t.device.type,enabled=False)


def ids(n,x):
    return torch.arange(n,device=x.device)


def batch_take(x,j):
    return x[ids(len(x),x).view(-1,*([1]*(j.ndim-1))),j]


def trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

