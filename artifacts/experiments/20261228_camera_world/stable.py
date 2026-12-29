"""Reproducibility guard for SISO state gradients and the small pixel position tables.
These choices do not require changing a saved model's parameterization.
"""

import contextlib
from unittest.mock import patch
import torch
import ordered


class Table(torch.autograd.Function):
    @staticmethod
    def forward(ctx, index, weight):
        ctx.save_for_backward(index)
        ctx.rows = weight.size(0)
        return torch.embedding(weight, index)

    @staticmethod
    def backward(ctx, dy):
        index = ctx.saved_tensors[0].reshape(-1)
        delta = dy.reshape(len(index), -1)
        with torch.autocast(device_type=dy.device.type, enabled=False):
            # Reduction over 81 indexed cells. Keep the original indices, and
            # sum at a fixed order. This is a small contraction, never a
            # dense replacement for the episodic memory.
            m = index[None, :] == torch.arange(ctx.rows, device=dy.device)[:, None]
            return None, m.to(delta.dtype) @ delta


@contextlib.contextmanager
def use():
    f = torch.nn.Embedding.forward

    def read(self, ids):
        if self.num_embeddings == 81 and self.training and torch.is_grad_enabled():
            assert not self.scale_grad_by_freq and not self.sparse and self.padding_idx is None
            assert self.max_norm is None and self.weight.dtype == torch.float32
            return Table.apply(ids, self.weight)
        return f(self, ids)

    old = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        with ordered.enable(), patch.object(torch.nn.Embedding, "forward", read):
            yield
    finally:
        torch.backends.cudnn.deterministic = old
