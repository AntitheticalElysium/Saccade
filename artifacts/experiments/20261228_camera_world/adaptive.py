"""Pressure on uncertainty in the real Mamba. No movement forecaster is added.
The state already computed at the preceding executed-command token steers
confidence in the sensed step, before the new picture is admitted.
"""

import contextlib
import hashlib
from pathlib import Path
from dataclasses import dataclass
from unittest.mock import patch
import sys
import torch
from torch import nn
from torch.nn import functional as F
import pilot
from pilot import R
import session as S
import replay
import local

# The older experimental launchers prepend their own directories.
# Load this experiment's judge by exact path, even if another is in scope.
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("current_camera_grade", Path(__file__).with_name("judge.py"))
judge = module_from_spec(spec)
spec.loader.exec_module(judge)
assert Path(judge.__file__).parent == Path(__file__).parent and judge.S is S


@dataclass
class WithCommand(S.History):
    command: torch.Tensor | None = None


class Adaptive(local.Camera):
    blind = False

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.last = nn.Linear(256, 48, bias=False)
            self.signal = nn.Linear(3, 48)
            self.variance = nn.Linear(48, 2)
        nn.init.zeros_(self.variance.weight)
        nn.init.zeros_(self.variance.bias)

    def remember(self, cmd, measured, first):
        # At the time of this decision the new percept and its outcome
        # have not been seen. The move occurred, so a step can be sensed.
        prev = cmd.masked_fill(first[..., None], 0.0)
        movement = measured * 8
        v = F.silu(self.last(F.layer_norm(prev.float(), (256,))) + self.signal(movement))
        scale = self.variance(v)
        out = (5 * (scale / 5).tanh()).exp()
        self.factor = torch.ones_like(out) if self.blind else out

    def noise(self, step):
        x, y = super().noise(step)
        return x * self.factor[..., 0], y * self.factor[..., 1]

    update = R.variants.replacement(
        local.Camera.update, [("square() * self.units", "square() * self.units * self.factor")]
    )


def replace_registry():
    old = S.Segment.hear
    finish = S.Segment.positions

    def modified(self, mod, args, y):
        if args[-1] == 0:
            head = args[0][:, 1::2]
            double = len(y) == 2 * self.n
            last = getattr(self.h, "command", None)
            if last is None:
                last = head.new_zeros((self.n, 1, 256))

            def extend(a):
                return torch.cat([a, a], 0) if double else a

            cmd = torch.cat([extend(last), head[:, :-1]], 1)
            self.tip = head[: self.n, -1:].detach().clone()
            with torch.autocast(y.device.type, enabled=False):
                self.read.remember(cmd, extend(self.u), extend(self.first))
            self.factor = self.read.factor[: self.n].detach()
        return old(self, mod, args, y)

    def positions(self, *args):
        y = finish(self, *args)
        self.next = WithCommand(**vars(self.next), command=self.tip)
        return y

    return modified, positions


@contextlib.contextmanager
def installed():
    update, end = replace_registry()
    with (
        patch.object(S.Segment, "hear", update),
        patch.object(S.Segment, "positions", end),
        patch.object(S, "Camera", Adaptive),
        patch.object(local, "Camera", Adaptive),
    ):
        yield


def train(name, stop=1024):
    import gc

    identity = pilot.hashes()
    file = Path(__file__)
    identity[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()

    def fingerprint():
        return identity

    run = R.variants.replacement(
        pilot.run,
        [
            ('name in ("pilot", "smoke")', 'name in ("adapt", "mini")'),
            ("replay.use(shared=True)", "test_context()"),
            (
                '            st = book["store"]',
                '            if i%16==0:gc.collect()\n            st = book["store"]',
            ),
        ],
        hashes=fingerprint,
        gc=gc,
        test_context=lambda: patch.object(Adaptive, "compare", replay.share(replay.contiguous_slices())),
    )
    with installed():
        run(name, int(stop))


def test(name, options):
    with installed():
        if name.endswith("blind"):
            # Distinct output paths but the same trained endpoint.
            name = name[:-5]
            with patch.object(Adaptive, "blind", True), remap(name):
                judge.run(name, options)
        else:
            judge.run(name, options)


@contextlib.contextmanager
def remap(name):
    original = judge.ROOT

    class Paths:
        def __truediv__(self, key):
            if str(key).startswith(name + "-") and str(key).endswith(".npz"):
                key = name + "blind-" + key[len(name) + 1 :]
            return original / key

    with patch.object(judge, "ROOT", Paths()):
        yield


if __name__ == "__main__":
    if sys.argv[1] == "run":
        train(*sys.argv[2:])
    elif sys.argv[1] == "test":
        test(sys.argv[2], sys.argv[3:] or judge.TESTS)
    elif sys.argv[1] == "check":
        import stream_check

        with installed():
            stream_check.run(sys.argv[2])
    else:
        raise ValueError()
