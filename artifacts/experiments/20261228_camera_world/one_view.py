"""One photometric gradient after a real view, instead of two more projected experiments."""

import json
from pathlib import Path
import sys
import torch
import scale
import instrument
import refine
from expected import R, S, judge as J
from view_model import error

HERE = Path(__file__).parent.resolve()


def signed(x, d, u):
    n, t = u.shape[:2]
    a = torch.stack([x[:, :-1], x[:, 1:]], 2).flatten(0, 2)
    b = torch.stack([x[:, 1:], x[:, :-1]], 2).flatten(0, 2)
    z = torch.stack([d[:, :-1], d[:, 1:]], 2).flatten(0, 2)
    step = torch.stack([S.O.inverse(u), u], 2).flatten(0, 2)
    with torch.enable_grad():
        k = step.new_zeros(n * t, requires_grad=True)
        alpha = k.repeat_interleave(2).exp()
        v = torch.cat([step[:, :2] * alpha[:, None], step[:, 2:]], -1)
        view, visible = S.O.warp(b, z, v)
        score = 0.5 * error(a, view, visible).sum()
        return torch.autograd.grad(score, k)[0].view(n, t)


def solution():
    return json.loads((HERE / "slope.json").read_text())["line"]


def use():
    new = R.variants.replacement(
        refine.optical,
        [
            (
                '    row = next(r for r in spec["arms"] if r["interval"] == spec["selected"])',
                "    row=solution()",
            )
        ],
        signed=signed,
        solution=solution,
    )
    return new()


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "cpu":
        import gain, slope

        x = slope.read(10, "rgb")[:2, :65].float() / 255.0
        with torch.no_grad():
            d = gain.model()(x.flatten(0, 1)).view(2, 65, 27, 27)
            v = slope.read(10, "instrument")[:2, 1:65]
            now = signed(x, d, v)
        plain = torch.stack([slope.local(a, b, c) for a, b, c in zip(x, d, v)])
        torch.testing.assert_close(now, plain, rtol=2.0e-5, atol=3.0e-7)
        with use():
            print("same", float((now - plain).abs().max()))
    elif op == "check":
        import stream_check

        with scale.use("cue"), use():
            stream_check.run("slope_check")
    elif op == "test":
        with scale.use("cue"), use(), instrument.rename("pilot", "slope"):
            J.run("pilot", J.TESTS)
    else:
        raise ValueError()
