from pathlib import Path
import sys, numpy as np, json, time, os
from importlib import import_module

here = Path(__file__).resolve().parent
cache = here / "run"
old = here.parent / "20261221_phase5"
sys.path.insert(0, str(old))
import panels as panel
from joint import *

pin = import_module("artifacts.experiments.20261221_phase5.replay").fix
sys.path.insert(0, str(here))


def start():
    setup()
    return pin()


def save(name, rec):
    tmp = here / f".{name}.tmp"
    tmp.write_text(json.dumps(rec, allow_nan=False, indent=1, default=lambda x: x.tolist()) + "\n")
    tmp.replace(here / f"{name}.json")


def units(n, seed=787987):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000)


def stat(x, w=None):
    x = np.array(x, dtype=float)
    if w is None:
        w = units(len(x))
    return dict(mean=x.mean(), ci=np.percentile((w @ x) / len(x), [2.5, 97.5]).tolist())
