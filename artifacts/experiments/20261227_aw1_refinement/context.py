"""Isolate the 27 December experiment from canonical Saccade and the earlier motor pilot."""

from pathlib import Path
import sys, json, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
S = HERE.parent / "20261227_ap1_shared"
G = HERE.parent / "20261226_motor_and_eye"
REVIEW = HERE.parent / "20261226_memory_review"
sys.path.insert(0, str(S))
import base as B
from base import TR, D, M, MO, WORLD, MAZE, ROOT, AS, torch, BASE, FAST, install, configuration
from saccade import watch as WA, gaze_rollout as GR
import torch.nn.functional as F

# The generated parent's trainer has no watch dependency. Only the new
# actor-side annotation tools use the old reference to the collector.
TR.WA = WA
sys.path.insert(0, str(G))
import judge as J, exam as E

assert HERE.name == "20261227_aw1_refinement"
assert not MAZE and WORLD == "craftax"
assert B.PACKAGE == Path(M.__file__).parent
assert J.M is E.M is M and J.TR is TR
assert G.resolve() != S.resolve()
MODE = json.loads((S / "decision.json").read_text())["settings"]
ACTORS = ("packed", "carry", "split", "late")
EXPANDED = ACTORS + ("parallel", "carry_direct", "split_skip", "early")
DIR = HERE / "run"


def frozen(*args, **kw):
    raise RuntimeError("Never use a prior motor pilot as this study’s parent.")


def identity():
    src = [HERE / n for n in ("context.py", "lessons.py", "policy.py", "stage.py")]
    src.extend(G / n for n in ("stream.py", "course.py", "awake.py"))
    src.extend(B.PACKAGE / n for n in ("watch.py", "motor.py"))
    return {str(p.relative_to(ROOT)): TR.file_sha256(p) for p in src}


def fingerprint(obj):
    import dataclasses

    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            h.update(str((tuple(x.shape), x.dtype)).encode())
            h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.tobytes())
        elif dataclasses.is_dataclass(x):
            for k in dataclasses.fields(x):
                visit(getattr(x, k.name))
        elif isinstance(x, dict):
            for k in sorted(x, key=repr):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            for k in x:
                visit(k)
        else:
            h.update(repr(x).encode())

    visit(obj)
    return h.hexdigest()


def to_device(tree, dev):
    import dataclasses

    if torch.is_tensor(tree):
        return tree.to(dev)
    if dataclasses.is_dataclass(tree):
        return type(tree)(*(to_device(getattr(tree, k.name), dev) for k in dataclasses.fields(tree)))
    if isinstance(tree, dict):
        return {k: to_device(v, dev) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(to_device(v, dev) for v in tree)
    return tree


def save(name, v, folder=HERE):
    p = folder / (name + ".json")
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(v, indent=1, allow_nan=False, default=lambda t: t.tolist()) + "\n")
    tmp.replace(p)


__all__ = [
    "F",
    "MO",
    "torch",
    "M",
    "E",
    "J",
    "D",
    "TR",
    "WA",
    "AS",
    "MAZE",
    "WORLD",
    "np",
    "GR",
    "BASE",
    "FAST",
    "install",
    "configuration",
    "ROOT",
    "save",
    "ACTORS",
    "EXPANDED",
    "DIR",
    "G",
    "S",
    "B",
    "MODE",
    "REVIEW",
    "HERE",
    "identity",
    "to_device",
    "frozen",
    "fingerprint",
]
