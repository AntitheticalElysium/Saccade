from pathlib import Path
import json
import numpy as np
import torch
from saccade import train as T, data as D, model as M
from saccade.eval import s1 as S, ap1_metrics as Q

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)
PAST = HERE.parent / "20261216_aw1_readouts" / "run"
ST = HERE.parent / "20261216_ap1_stability" / "run"
WD = HERE.parent / "20261216_world_diagnostics"
EF = HERE.parent / "20261216_eye_finetune"
W = T.ROOT / "artifacts/saccade_ap1/p1_world1"


def read(p):
    return json.loads(p.read_text())


def write(name, z):
    p = HERE / (name + ".json")
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(z, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    t.replace(p)


def save(key, **kw):
    p = OUT / (key + ".npz")
    tmp = p.with_suffix(".partial.npz")
    np.savez(tmp, **kw)
    tmp.replace(p)


def data(key):
    return dict(np.load(OUT / (key + ".npz")))


def measure(e, x, mask=None, y=None):
    return Q.measure(x, np.ones_like(x, dtype=bool) if mask is None else mask, e, y)


def make(device="cuda"):
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    split = D.load_split(cfg)
    m = M.M0(cfg).to(device)
    T.set_reward_values(m, split["train"])
    T.set_location(m, cfg)
    m.load_state_dict(ck["model"])
    return m.eval().requires_grad_(False), cfg, split


__all__ = ["D", "S", "T", "M", "Q", "np", "torch"]
