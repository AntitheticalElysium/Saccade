"""Experimental motor adjoint. Keep the same long reads, return only trainable columns.

Inference uses PyTorch. The gradient path is tested against that of SDPA.
Fixed addresses, poses, sensor values and timestamps are data. The first
192 components of K and the middle 96 of V lead to trainable parameters.
Q needs a full derivative, including its geometry and abstention terms.
"""

import os
import torch
import triton
import triton.language as tl
import packing


@triton.jit
def _adjoint(Q, K, V, DO, Z, Delta, DS, DM, N: tl.constexpr, T: tl.constexpr, ROWS: tl.constexpr, LANES: tl.constexpr):
    # All 64 x N scores for a single frame. Independent strips across the long axis.
    b = tl.program_id(1)
    n = tl.program_id(0) * T + tl.arange(0, T)
    rows = tl.arange(0, ROWS)
    qidx = b * ROWS + rows
    kidx = b * (N + 1) + n + 1
    z = tl.load(Z + qidx)
    delta = tl.load(Delta + qidx)
    s = tl.full((ROWS, T), 0, tl.float32)
    dp = tl.full((ROWS, T), 0, tl.float32)
    for start in tl.static_range(0, 256, LANES):
        col = start + tl.arange(0, LANES)
        q = tl.load(Q + qidx[:, None] * 256 + col[None, :])
        k = tl.load(K + kidx[:, None] * 256 + col[None, :])
        s = tl.dot(q, tl.trans(k), s)
        u = tl.load(DO + qidx[:, None] * 256 + col[None, :])
        v = tl.load(V + kidx[:, None] * 256 + col[None, :])
        dp = tl.dot(u, tl.trans(v), dp)
    p = tl.exp(s - z[:, None])
    ds = (p * (dp - delta[:, None])).to(tl.bfloat16)
    tl.store(DS + qidx[:, None] * N + n[None, :], ds)
    for start in tl.static_range(0, 192, 64):
        col = start + tl.arange(0, 64)
        q = tl.load(Q + qidx[:, None] * 256 + col[None, :])
        dk = tl.dot(tl.trans(ds), q)
        tl.store(DM + (b * N + n[:, None]) * 288 + col[None, :], dk)
    for start in tl.static_range(0, 96, 32):
        col = start + tl.arange(0, 32)
        u = tl.load(DO + qidx[:, None] * 256 + 80 + col[None, :])
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), u)
        tl.store(DM + (b * N + n[:, None]) * 288 + 192 + col[None, :], dv)


def plain(q, k, v, dy, z, delta):
    # The null candidate is the first row. It has zero value and one nonzero key.
    p = torch.exp((q.float() @ k[:, 1:].float().mT) - z[:, :, None])
    ds = (p * ((dy.float() @ v[:, 1:].float().mT) - delta[..., None])).to(q.dtype)
    dk = ds.mT @ q[:, :, :192]
    dv = p.to(q.dtype).mT @ dy[:, :, 80:176]
    return ds, torch.cat((dk, dv), 2)


class LiveColumns(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kt, km, wm, look, sharp, i, j, ek, ev):
        k, v = packing.pack(kt, km, wm, look, sharp, i, j, ek, ev)
        ctx.mark_non_differentiable(k, v)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(i, j)
        ctx.meta = [(x.shape[0], x.dtype) for x in (kt, km, wm)]
        # A single zero, expanded without allocating. Incoming gradient is
        # the sum across all reads sharing these memories.
        link = k.new_zeros(()).expand(*i.shape, 288)
        return k, v, link

    @staticmethod
    def backward(ctx, ignored1, ignored2, delta):
        assert ignored1 is None and ignored2 is None
        i, j = ctx.saved_tensors
        parts = delta.split((64, 128, 96), -1)
        out = [packing.scatter(d, k, *m) for d, k, m in zip(parts, (j, i, i), ctx.meta)]
        return (*out, None, None, None, None, None, None)


def fast_forward(q, k, v):
    if q.is_cuda:
        r = torch.ops.aten._scaled_dot_product_flash_attention.default(q[:, None], k[:, None], v[:, None], scale=1.0)
        return r[0][:, 0], r[1][:, 0, : q.shape[1]].contiguous()
    s = q.float() @ k.float().mT
    return (s.softmax(-1) @ v.float()).to(q.dtype), s.logsumexp(-1)


def gradient(q, k, v, y, z, go, reference=False):
    # Use the original output in the softmax correction, as in FlashAttention.
    # The q derivative includes every field, not just the part that trains K.
    b, t, d = q.shape
    e = k.shape[1] - 1
    dy = go.contiguous()
    delta = (y.float() * dy.float()).sum(-1)
    if q.is_cuda and not reference:
        tile = int(os.environ.get("QS_E", "64"))
        assert t == 64 and e % tile == 0 and d == 256
        ds = q.new_empty((b, t, e))
        compact = q.new_empty((b, e, 288))
        _adjoint[(e // tile, b)](
            q, k, v, dy, z, delta, ds, compact, e, tile, t, 32, num_warps=int(os.environ.get("QS_W", "4")), num_stages=2
        )
    else:
        ds, compact = plain(q, k, v, dy, z, delta)
    # The null key is nonzero in column 245 alone.
    dq = torch.bmm(ds, k[:, 1:], out_dtype=torch.float32) if q.is_cuda else torch.bmm(ds.float(), k[:, 1:].float())
    dq[:, :, 245] -= delta * torch.exp(q[:, :, 245].float() - z)
    return dq.to(q.dtype), compact


class Active(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, link):
        # All projections and sensor-derived key components are already rounded.
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        with torch.autocast("cuda", enabled=False):
            y, z = fast_forward(q, k, v)
        ctx.save_for_backward(q, k, v, y, z)
        return y

    @staticmethod
    def backward(ctx, go):
        with torch.autocast("cuda", enabled=False):
            dq, compact = gradient(*ctx.saved_tensors, go)
        return dq, None, None, compact


class Rebuild(torch.autograd.Function):
    """Release expanded K,V after the last forward round.
    Saved inputs refer to the compact tables, addresses and geometric
    facts, which are fixed through the step. The shared link accumulates
    all four answers before sending their gradient to each unique row.
    """

    @staticmethod
    def forward(ctx, q, k, v, link, *inputs):
        with torch.autocast("cuda", enabled=False):
            y, z = fast_forward(q, k, v)
        ctx.save_for_backward(q, y, z, *inputs)
        return y

    @staticmethod
    def backward(ctx, go):
        q, y, z, *inputs = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            k, v = packing.pack(*inputs)
            dq, columns = gradient(q, k, v, y, z, go)
        return dq, None, None, columns, *([None] * len(inputs))


class Bank:
    dtype = torch.bfloat16

    def __init__(self, tables, indices, rebuild=False):
        self.step = int(os.environ.get("QS_PANEL", "64"))
        self.parts = []
        self.operator = Rebuild if rebuild and len(indices[0]) > 64 else Active
        for lo in range(0, len(indices[0]), self.step):
            inputs = (*tables, *(v[lo : lo + self.step] for v in indices))
            result = LiveColumns.apply(*inputs)
            self.parts.append((*result, *(v.detach() for v in inputs)) if self.operator is Rebuild else result)

    def answer(self, q):
        out = [self.operator.apply(z.contiguous(), *args) for z, args in zip(q.split(self.step), self.parts, strict=True)]
        return out[0] if len(out) == 1 else torch.cat(out, 0)


def lookup(self, h, there, given, bulk, key, contents, asked=None):
    if not isinstance(key, Bank):
        return packing.original(self, h, there, given, bulk, key, contents, asked)
    q = self.pose(h, there, given, bulk).to(key.dtype)
    if asked is not None:
        asked.append(q)
    out = key.answer(q)
    return self.back(out.unflatten(1, (*h.shape[1:3], -1)).flatten(-2))
