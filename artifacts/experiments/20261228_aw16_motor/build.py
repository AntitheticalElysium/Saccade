"""AW1.6's motor is the canonical one (saccade/motor.py, as it stood at COMMIT), given a camera: these edits and nothing else. Each must find its text exactly once.

    python build.py          # -> arm/motor.py, and its hash in package.json (kept: a motor that changed can't pass for this one)

Unchanged, therefore: one set of eight tokens; four layers before the look, four after; the thought carried on, moved by what the look changed; its four rounds of questions, in everyone's way of
asking; its own last thoughts; how it watches (Watcher), beside a world that learns nothing from it.
"""
import hashlib, json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "6050134f"                                                      # "motor-eye-motor", canonical on 28 December

EDITS = [
    ("what it says of itself", '''From 20261224_maze_motor and 20261225_grown_together; around the look by Codex, 20261226_motor_and_eye/stream.py and 20261227_aw1_refinement/policy.py.
"""
''', '''From 20261224_maze_motor and 20261225_grown_together; around the look by Codex, 20261226_motor_and_eye/stream.py and 20261227_aw1_refinement/policy.py.

With a camera (AW1.6, made by 20261228_aw16_motor/build.py): a place is a point in space, given as it lies from the body, along the body's own axes. The sky isn't anywhere.
"""
'''),
    ("what it needs", '''import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from saccade import asking as AS, model as M
''', '''import math
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from saccade import asking as AS, model as M, space as SP
'''),
    ("the body: a camera's axes, not a cell of the screen; and the world's attention, which this package doesn't hand out", '''def standing(store):
    """From a frame's position to the spot where the body stands, view cell 31: between its neighbours (its own cell shows the body, never the world)."""
    return store.offset[store.slot[[30, 32]].long()].float().mean(0)
''', '''def body(pose):
    """The camera's own axes in the world, from a frame's geometry [.., SIZE]: ahead, left, up [.., 3, 3]. No floor and no upright body is assumed (20261224_maze_motor/world.py)."""
    v = SP.view(pose)[..., :3]
    ahead = F.normalize(v[..., 2, :], dim=-1)
    right = F.normalize(v[..., 0, :] - (v[..., 0, :] * ahead).sum(-1, keepdim=True) * ahead, dim=-1)
    return torch.stack([ahead, -right, torch.linalg.cross(right, ahead, dim=-1)], -2)


FAR = 95.                                                                # metres: a cell that shows nothing nearer shows the sky (the camera's depth ends at 100)
PLAIN = dict(forward=M.Block.forward, dense_time=M.Block.dense_time)     # the world's layers as they are written, whatever faster form the training has put in their place


class Listen(TorchFunctionMode):
    """Keeps the keys and values of every attention made inside it."""

    def __init__(self):
        super().__init__()
        self.heard = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            self.heard.append(args[1:3])
        return func(*args, **(kwargs or {}))
'''),
    ("overhearing the world's pass", '''    M.place_context(den, a["x"], c["prev_action"], a["memory"], c["fixation"], c["episode"], c["valid"], c["position"], run, cfg, dice, heard)
''', '''    with patch.multiple(M.Block, **PLAIN), Listen() as ear:
        M.place_context(den, a["x"], c["prev_action"], a["memory"], c["fixation"], c["episode"], c["valid"], c["position"], run, cfg, dice)
    heard = ear.heard[1::2]                                              # (each layer attends twice, the coarse tokens, then the glimpse's: the second time to every token)
'''),
    ("... whose keys come stream by stream", '''        k, v = (z.unflatten(0, (B, -1)) if blk.temporal else z for z in kv)                                  # [B, L, H, n, 64]; temporal: [B, H, L, (w + 1) n, 64]
''', '''        k, v = (z.unflatten(0, (B, -1)) for z in kv)                                                         # [B, L, H, n, 64]; temporal: [B, H, L, (w + 1) n, 64]
'''),
    ("where a memory lies from here", '''            flat = lambda x: F.pad(x, (0, AXES - 2))                     # (no heights in a grid seen from above; and the body faces one way)
            b = store.pos[:, :stop].flatten(0, 1)[i].float() - seen.pos.flatten(0, 1)[:, None].float()
            a, b = flat(b + store.offset.float()[cell] - standing(store)), flat(b)                              # where it is from here, and where I stood
            age, face = (now[:, None] - row).clamp(min=1).float().log()[..., None], a.new_tensor([1., 0., 0.]).expand_as(a)
''', '''            me, axes, spot = SP.eye(seen.pos).flatten(0, 1)[:, None], body(seen.pos).flatten(0, 1), store.point[:, :stop].flatten(0, 2)[j]
            a, b, face = ((x @ axes.mT) for x in (spot[..., :3] - me, store.eye[:, :stop].flatten(0, 1)[i] - me, store.ahead[:, :stop].flatten(0, 1)[i]))      # where it is from
            age, ok = (now[:, None] - row).clamp(min=1).float().log()[..., None], ok & (spot[..., 3] < FAR)                                                     # here, where I stood, which way I faced
'''),
]


def build():
    text = subprocess.check_output(["git", "show", f"{COMMIT}:saccade/motor.py"], cwd=HERE, text=True)
    for what, old, new in EDITS:
        assert text.count(old) == 1, (what, text.count(old))
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    out, kept = HERE / "arm/motor.py", HERE / "package.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build())
    digest = {"motor.py": hashlib.sha256(out.read_bytes()).hexdigest()}
    if not kept.exists():
        kept.write_text(json.dumps(digest, indent=1) + "\n")
    assert json.loads(kept.read_text()) == digest, "not the motor that was built before (delete package.json if that is meant)"
    print("arm/motor.py", digest["motor.py"][:12])
