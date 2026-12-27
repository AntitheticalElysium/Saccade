# ruff: noqa: E402, F401
"""Private, guarded measurement of the three-read maze world. No persistent change to its source."""

import sys
from pathlib import Path
import hashlib
import contextlib
import json
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)
H = HERE.parent / "20261227_ap16_mazes"
F = HERE.parent / "20261226_query_speed"
X = HERE.parent / "20261227_monitor_cost"
sys.path.insert(0, str(H))
import base as B
from base import D, M, TR, AS, FU, FAST, torch, configuration, install
import variants
import numpy as np

REFERENCE = TR.p1_losses
BLOCK = M.Block.forward
MIXER = M.FunctionalMamba3.forward
BELIEF = M.Belief.forward
READ = M.PlaceMemory.read


def hashes():
    files = [H / n for n in ("base.py", "build.py", "package.json", "card.py", "run.py")]
    files.extend([F / (n + ".py") for n in B.FILES])
    files.append(F / "tune_maze.json")
    return {str(x.relative_to(HERE.parent)): hashlib.sha256(x.read_bytes()).hexdigest() for x in files}


def check():
    import quiet

    quiet.start()
    return verify_parent()


def verify_parent():
    # The staging code owns production scheduling. Benchmarks always use check().
    assert B.MAZE and Path(M.__file__).parent == H / "arm/maze/saccade"
    anchor = json.loads((HERE.parent / "20261227_localization_review/measurement_price.json").read_text())
    assert FAST == anchor["mode"]
    sources = hashes()
    for name, digest in anchor["sources"].items():
        assert sources[H.name + "/" + name] == digest
    return sources


def save(fn, data):
    path = HERE / f"{fn}.json"
    path.with_suffix(".partial").write_text(
        json.dumps(data, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )
    path.with_suffix(".partial").replace(path)


@contextlib.contextmanager
def optimized(tag):
    flags = set(tag.split("+")) - {"reference"}
    with contextlib.ExitStack() as stack:

        def use(obj, name, new):
            stack.enter_context(patch.object(obj, name, new))

        if flags:
            import speedups

            speedups.apply(flags, use, stack)
        if flags:
            raise ValueError(flags)
        yield


def phase(stage):
    cfg = configuration()
    assert stage in ("start", "learn", "middle", "short", "long", "uniform", "cold256")
    length = 256 if stage in ("long", "cold256") else 64
    if stage not in ("start",):
        cfg["fixation"]["predictive_eye"].update(label_after_frames=0, bootstrap_sites=32, bootstrap_steps=24)
    if stage in ("short", "long", "uniform", "cold256"):
        cfg["shortcut"]["bootstrap_start"] = 0
    if stage not in ("start", "learn"):
        cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 0)
    return cfg, length, stage in ("middle", "short", "long")


@contextlib.contextmanager
def serve(use):
    if not use:
        yield
        return
    old = TR.Controller.learn

    def train(self, n):
        old(self, n)
        if self.initialized and not self.served_version:
            self.published.load_state_dict(self.candidate.state_dict())
            self.served_version = self.version
            self.mixture.fill_(self.settings["learned_share"])

    with patch.object(TR.Controller, "learn", train):
        yield
