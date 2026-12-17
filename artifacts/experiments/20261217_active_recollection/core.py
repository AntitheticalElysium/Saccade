"""Common imports. All artifacts private to this experiment."""

from pathlib import Path
from importlib import import_module as mod
import json
import time
import sys
import numpy as np
import torch
from saccade import model as M, data as D, train as T, chooser as C, gaze_credit as GC, gaze_rollout as GR
from saccade.eval import ap1_metrics as Q, s1 as S

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
RUN.mkdir(exist_ok=True)
F = "artifacts.experiments."
LAST = F + "20261217_memory_in_action."
LASTDIR = ROOT.parent / "20261217_memory_in_action"
READ = F + "20261217_learned_place_read."
R = mod(READ + "readscore")
REC = mod(READ + "fit")
OLD = mod(F + "20261216_prospective_choice.lab")
W = OLD.W
DEV = torch.device("cuda")
SEEDS = (9123, 9124, 9125)


def log(*args):
    print(*args, flush=True)


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def write(k, x):
    p = ROOT / (k + ".json")
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(x, indent=1, allow_nan=False, default=lambda a: a.tolist()) + "\n")
    t.replace(p)


def save(k, **v):
    t = RUN / (k + ".part.npz")
    np.savez(t, **v)
    t.replace(RUN / (k + ".npz"))


def exists(k):
    return (RUN / (k + ".npz")).exists()


def load(k):
    return dict(np.load(RUN / (k + ".npz")))


def cat(rows):
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}


def guard():
    for _ in range(80):
        if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) > 6 * 1024**2:
            return
        time.sleep(10)
    raise RuntimeError("host memory unavailable")


def coeff():
    return tuple(torch.load(REC.RUN / "coef.pt", map_location="cpu", weights_only=False)["coef"].tolist())


def world(dev=DEV):
    m, cfg, s = OLD.make(dev)
    m.denoiser.checkpoint = False
    return m, cfg, s


def se(e, a, mask=None, reference=None):
    return Q.measure(a, np.ones_like(a, bool) if mask is None else mask, e, reference)


def rng(seed, dev=DEV):
    return torch.Generator(device=dev).manual_seed(int(seed))


def peak():
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


__all__ = ["np", "torch", "M", "C", "T", "GR", "GC", "Q", "S", "D", "time", "sys", "mod"]
