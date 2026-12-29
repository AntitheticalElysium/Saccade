"""Carry a learned, time-specific confidence through the real controller and learner.
Only the increment gets scaled, including its conditional extra terms. No pose reset is scaled.
The prior and derivative reuse the scale for that packet even if a later one has already run.
"""

import contextlib
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
import json
import sys
import hashlib
import end_check as E
import active
import replay
import quick_live as quick
from expected import R, S
from adaptive import Adaptive
import scale
import online
import chronology

HERE = Path(__file__).parent.resolve()


def compiled():
    text = (HERE / "live.cu").read_text()
    for a, b in [
        ('#include "../20261228_maze_clock/walk3.cu"', '#include "../../20261228_maze_clock/walk3.cu"'),
        ("growth(var,step[b])", "growth(var+b*7,step[b])"),
        ("growth(Var,u)", "growth(Var+i*7,u)"),
        (
            "n=n+Vec{plus*plus,plus*plus,spin*spin*.05f};",
            "n=n+scale3(Var[7*i+6],Vec{plus*plus,plus*plus,spin*spin*.05f});",
        ),
    ]:
        assert text.count(a) == 1
        text = text.replace(a, b)
    path = HERE / "run" / ("withscale-" + hashlib.sha256(text.encode()).hexdigest()[:14] + ".cu")
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    return R.variants.replacement(quick.load, [('file = HOME / "live.cu"', "file = srcfile")], srcfile=path)


class Live(E.Live):
    def before(self):
        # Leave the original graph's allocations alive, including the scale.
        prev = None if self.static is None else self.static[-1]
        if self.static is not None:
            self.static = self.static[:-1]
        active.Capture.before(self)
        i = self.now % 64
        if not i:
            block = self.span.blocks[-1]
            self.sensor.collect(block.h, block.current, len(block.current))
            self.power = self.sensor.factor
        if prev is None:
            prev = torch.empty_like(self.power[:, :1], memory_format=torch.contiguous_format)
        prev.copy_(self.power[:, i : i + 1])
        self.static = (*self.static, prev)
        if self.wanted is not None:
            self.saved.extend([tuple(x[row : row + 1].clone() for x in self.static) for row in self.wanted])
            self.wanted = None

    def hear(self, mod, args, y):
        original = self.static
        self.static = original[:-1]
        self.sensor.factor = original[-1]
        try:
            return active.Capture.hear(self, mod, args, y)
        finally:
            self.static = original

    def after(self):
        self.sensor.factor = self.power
        return active.Capture.after(self)


def piece(net, k, y, mu, p, step, first, s, visible, past, fast):
    net.factor = past[-1]
    return Adaptive.update(net, k, y, mu, p, step, first, s, visible, past[:-1], fast)


@contextlib.contextmanager
def graphs(cls):
    ordinary = replay.use

    @contextlib.contextmanager
    def full(*args, **opts):
        with (
            patch.object(replay, "Camera", cls),
            patch.object(replay, "PIECE", piece),
            ordinary(*args, **opts) as c,
        ):
            saved = cls.update

            def remind(self, k, y, mu, p, step, first, s, visible, past, fast):
                return saved(self, k, y, mu, p, step, first, s, visible, (*past, self.factor), fast)

            with patch.object(cls, "update", remind):
                yield c

    with patch.object(replay, "use", full), patch.object(replay, "PIECE", piece):
        yield


@contextlib.contextmanager
def flags():
    saved = quick.flags

    def scaled(m):
        params = saved(m)
        assert m.factor.shape[1:] == (1, 2)
        f = m.factor[:, 0, :1]
        a = params[0][None] * f
        return (torch.cat([a, f], 1).contiguous(), *params[1:])

    with patch.object(quick, "load", compiled()), patch.object(quick, "flags", scaled):
        yield


def portion(book, rows):
    h = book["h"]
    return type(h)(*(E.state_group(x, rows) for x in vars(h).values()))


@contextlib.contextmanager
def use(kind="frozen"):
    assert kind in ("frozen", "online")
    cls = online.Online if kind == "online" else scale.Scalar

    def extra(net):
        data = torch.load(HERE / "run" / "online.pt", map_location="cpu", weights_only=False, mmap=True)
        net.load_state_dict(data["model"])

    program = R.variants.replacement(
        E.chronology_step,
        [
            ('book["h"] = S.History(', 'book["h"] = type(place_after[0])('),
        ],
        portion=portion,
    )
    with (
        online.active("cue") if kind == "online" else scale.use("cue"),
        flags(),
        graphs(cls),
        patch.object(E, "Live", Live),
        patch.object(E, "chronology_step", program),
        patch.object(E, "build_pilot", extra if kind == "online" else E.build_pilot),
    ):
        yield


if __name__ == "__main__":
    mode, name = sys.argv[1:3]
    if mode == "agree":
        import agreement

        with use(sys.argv[5] if len(sys.argv) > 5 else "frozen"):
            agreement.run(name, int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "price":
        with use(sys.argv[3]):
            E.run(name, *sys.argv[4:])
    elif mode == "compare":
        import speed_test

        base_build = E.A.build

        def trained(*args, **kw):
            model, cfg, opt, state, streams = base_build(*args, **kw)
            E.build_pilot(model)
            return model, cfg, opt, state, streams

        with use("frozen"), patch.object(E.A, "build", trained):
            assert "pool" in name
            speed_test.run(name)
    elif mode == "blocks":
        import stages

        with use("frozen"):
            stages.price(name, *sys.argv[3:])
    elif mode == "profile":
        import whole_trace

        with use("frozen"):
            whole_trace.run(name, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif mode == "replay":
        import continuity

        with use("frozen"):
            continuity.exercise(name, *sys.argv[3:])
    else:
        raise ValueError()
