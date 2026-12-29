"""Selective checkpoint for each feed-forward output. Scope is one checkpointed call.
The backward still differentiates the same matrix product. Replaying the
projection neither changes its parameters nor runs the matrix product twice.
"""

import contextlib
from unittest.mock import patch
import torch
from torch.nn import functional as F
from runtime import M


class Down(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, slot):
        assert x.dtype == w.dtype == torch.bfloat16 and x.is_contiguous() and w.shape == (256, 688)
        ctx.save_for_backward(x, w)
        if not slot:
            y = F.linear(x, w)
            slot.append((x.shape, y.detach()))
            return y
        size, result = slot[0]
        assert x.shape == size
        return result

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dy = grad.flatten(0, -2)
        return (dy @ w).reshape_as(x), dy.mT @ x.flatten(0, -2), None


@contextlib.contextmanager
def projections():
    # variants.replacement constructs a private globals dictionary for
    # the staged Denoiser.forward. Bind the symbol that executes the call.
    namespace = M.Denoiser.forward.__globals__
    original = namespace["checkpoint"]
    assert original is M.checkpoint
    invoked = []

    def call(work, *args, **kw):
        defaults = getattr(work, "__defaults__", None)
        if not (defaults and isinstance(defaults[0], M.Block)):
            return original(work, *args, **kw)
        invoked.append(1)
        block = defaults[0]
        slot = []

        def down(x):
            return Down.apply(x, block.down.weight.to(dtype=x.dtype), slot)

        def saved(*a):
            with patch.object(block.down, "forward", down):
                return work(*a)

        return original(saved, *args, **kw)

    namespace["checkpoint"] = call
    try:
        yield
        if not invoked:
            raise RuntimeError("No checkpointed layer used the cache")
    finally:
        namespace["checkpoint"] = original
