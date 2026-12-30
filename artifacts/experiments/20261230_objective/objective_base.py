"""Shared entry point for the objective tests. Only the sibling AP1.7 experiment supplies model code."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
OR=O/"run"
J=O.parent/"20261230_ap17"
sys.path.insert(0,str(J))
from startup import *
import train17 as A
import world17 as W
import relation17 as S
import senses, eye17 as Eye, replay17 as R, selection17 as SEL, metrics17 as MET
from contextlib import contextmanager, ExitStack
import math, time, os
assert HERE==J
assert Path(S.__file__).resolve()==J/"relation17.py"
BASE=json.loads((J/"training.json").read_text())
STEPS=(250,750,1250,1875,2500)


def report(name,d,where=O):
    save(name,d,where)


def original(k):
    if not k:
        return W.model(cfg17()).eval()
    net,_,h=R.load(k)
    assert h==BASE["checkpoints"][f"step{k:04d}.pt"]
    return net.requires_grad_(True)


def norm(v):
    return torch.stack([s.detach().float().square().sum() for s in v if s is not None]).sum().sqrt()


def signature(cfg):
    prov=A.identity(cfg)
    assert A.fingerprint(prov)==json.loads((J/"recovery.json").read_text())["signature"]
    return prov


def rng(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))
