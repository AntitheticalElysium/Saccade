"""Frozen, read-only imports of the prior reference implementation and inputs."""

from importlib import import_module
import json
import time
from pathlib import Path
import numpy as np
import torch

PKG = "artifacts.experiments.20261216_ap1_integration"
C = import_module(PKG + ".common")
R = import_module(PKG + ".dream")
A = import_module(PKG + ".path_stats")
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)


def write(name, record):
    (HERE / (name + ".json")).write_text(
        json.dumps(record, indent=1, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )


def save(name, **z):
    tmp = OUT / (name + ".partial.npz")
    np.savez_compressed(tmp, **z)
    tmp.replace(OUT / (name + ".npz"))


def parts(name, n=24):
    paths = sorted(OUT.glob(name + "[0-9][0-9][0-9].npz"))
    if n:
        assert len(paths) == n, (name, len(paths))
    return C.combine([dict(np.load(p)) for p in paths])


def plans(a):
    other = a.copy()
    moves = np.random.default_rng(812113).integers(1, 5, size=len(a))
    other[:, 0] = np.where((a[:, 0] >= 1) & (a[:, 0] <= 4), 5, moves)
    assert (other[:, 0] != a[:, 0]).all()
    return np.stack((a, other), 1)


def output(*args):
    print(*args, round(time.monotonic(), 1), flush=True)


measure = C.measure
__all__ = [
    "A",
    "C",
    "R",
    "HERE",
    "OUT",
    "np",
    "torch",
    "save",
    "parts",
    "write",
    "plans",
    "output",
    "measure",
]
