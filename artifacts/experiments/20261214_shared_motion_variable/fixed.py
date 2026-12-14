"""Post-training intervention on the relative rotations at frozen weights, including the prefix."""

import sys, inspect
from .core import World, OUT
from . import screen


def without(seed, arm, variant):
    w = World(seed, "spatial", variant)
    w.arm = "native"
    for k in ("forward", "step", "glimpse_step"):
        delattr(w.den, k)
    for b in w.den.blocks:
        if b.temporal:
            delattr(b, "dense_time")
    return w


def run(seed, variant):
    # Keep original final spatial model as baseline; only the temporal rotations are changed.
    src = inspect.getsource(screen.run)
    mark = 'f"screen_{seed}_{arm}_{'
    assert src.count(mark) == 2
    src = src.replace(mark, 'f"no_rotations_{seed}_{arm}_{')
    d = dict(vars(screen), World=without)
    exec(compile(src, "<fixed-rotation test>", "exec"), d)
    d["run"](seed, "spatial", [variant])


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
