from pathlib import Path
from importlib import import_module
import time
import json
import sys
import torch
import numpy as np
from saccade import model as M, data as D, train as T
from saccade.eval import s1 as S, ap1_metrics as Q

P = "artifacts.experiments.20261216_prospective_choice"
OLD = import_module(P + ".lab")
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
RUN.mkdir(exist_ok=True)
W = OLD.W


def log(*args):
    print(*args, flush=True)


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def write(k, o):
    p = ROOT / (k + ".json")
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(o, indent=1, default=lambda x: x.tolist(), allow_nan=False) + "\n")
    q.replace(p)


def save(k, **x):
    p = RUN / (k + ".npz")
    q = p.with_suffix(".tmp.npz")
    np.savez(q, **x)
    q.replace(p)


def restore(k):
    return dict(np.load(RUN / (k + ".npz")))


def cat(a):
    return {k: np.concatenate([r[k] for r in a]) for k in a[0]}


def measure(e, x, m=None, y=None):
    return OLD.measure(e, x, m, y)


def guard():
    for _ in range(100):
        if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) > 6 * 1024**2:
            return
        time.sleep(10)
    raise MemoryError


__all__ = ["np", "torch", "M", "S", "T", "D", "Q", "time", "sys"]
