from pathlib import Path
from importlib import import_module
import json
import numpy as np
import torch
from saccade import model as M, train as T, data as D  # noqa: F401

BASE = "artifacts.experiments."
P = import_module(BASE + "20261214_spatial_motion.world")
Q = import_module(BASE + "20261214_spatial_motion.stats")
F = import_module(BASE + "20261214_shared_motion_variable.fit")
X = import_module(BASE + "20261214_shared_motion_variable.reproduce")
live = P.live
old = P.prev
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
PARTS = OUT / "parts"
PARTS.mkdir(exist_ok=True)
SEEDS = Q.SEEDS
DELTA = Q.DELTA


def init(seed):
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(2112 * 2**20 / total, 0.38))
    X.configure(4, 2 if seed == 73034 else 4, 1, 1)
    return P.World(seed, "native")


def dump(p, data):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    temp.replace(p)


def save(p, **kwargs):
    tmp = p.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(p)


def combine(rows):
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}


def reward(w, b):
    head = w.m.outcome
    with T.autocast(w.device, w.cfg):
        h = head.features(b, None)
        lp = head.bin_logp(h)
    return (lp.exp() * head.bin_value).sum(-1)[:, 0].float()


def align(w, p, v, prev, pv):
    before = w.reader(prev[:, 0].float(), pv[:, 0].float())
    after = w.reader(p[:, 0].float(), v[:, 0].float())
    return live.measured(prev[:, 0].float(), p[:, 0].float(), before, after)


def measure(w, p, cls, prev, ref):
    return live.measured(prev[:, 0].float(), p, ref, cls)
