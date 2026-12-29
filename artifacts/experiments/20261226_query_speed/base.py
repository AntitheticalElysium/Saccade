"""Only loads the immutable pilot arm. Must select environment at process start."""

import os, sys, hashlib
from pathlib import Path

DIR = Path(__file__).resolve().parent
ARM = DIR.parent / "20261225_grown_together"
ROOT = DIR.parents[2]
WORLD = os.environ["SPEED_WORLD"]
assert WORLD in ("craftax", "maze")
MAZE = WORLD == "maze"
SOURCE = ARM / "arm" / WORLD
BASE = ROOT / "artifacts" / ("saccade_asking_" + WORLD) / "p1_world1"
sys.path[:0] = [str(SOURCE), str(ARM)]
import torch
from saccade import model as M, motor as MO, data as D, train as TR, asking as AS, fused as FU

assert Path(M.__file__).resolve().parent == SOURCE / "saccade"


def check():
    for v in (DIR / "base.sha256").read_text().splitlines():
        h, f = v.split()
        if "/arm/" + WORLD + "/" not in f:
            continue
        with (ROOT / f).open("rb") as fp:
            assert hashlib.file_digest(fp, "sha256").hexdigest() == h, f


check()


__all__ = ["torch", "TR", "M", "MO", "D", "AS", "FU", "DIR", "ROOT", "ARM", "WORLD", "BASE", "MAZE", "SOURCE"]
