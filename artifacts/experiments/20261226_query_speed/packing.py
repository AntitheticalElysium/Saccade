"""Gather the two 256-wide motor tensors at their final addresses.

The padding, null element, relative geometry, and original draws are retained.
Do not materialise three gradient-bearing intermediate tables of size
[draws, feature] just to concatenate, pad and then split them again.
Large frame batches can partition the attention only, leaving the temporal
graph through the entire motor intact.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import triton
import triton.language as tl
import os
from base import MO


@triton.jit
def _write(KT, KM, WM, Look, Sharp, I, J, EK, EV, Key, Val, Count, Entries: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < Count
    pos = row % (Entries + 1)
    use = valid & (pos != 0)
    r = row - row // (Entries + 1) - 1
    i = tl.load(I + r, use, 0).to(tl.int32)
    j = tl.load(J + r, use, 0).to(tl.int32)
    c = tl.arange(0, 256)
    off = row[:, None] * 256 + c[None, :]
    col = c[None, :]
    ok = use[:, None]
    a = tl.load(KT + j[:, None] * 64 + col, ok & (col < 64), 0.0).to(tl.bfloat16)
    b = tl.load(KM + i[:, None] * 128 + col - 64, ok & (col >= 64) & (col < 192), 0.0).to(tl.bfloat16)
    d = tl.load(EK + r[:, None] * 54 + col - 192, ok & (col >= 192) & (col < 246), 0.0)
    key = tl.where(col < 64, a, tl.where(col < 192, b, d))
    key = tl.where((pos[:, None] == 0) & (col == 245), 1.0, key.to(tl.float32))
    tl.store(Key + off, key, valid[:, None])
    e = tl.load(Look + j[:, None] * 16 + col, ok & (col < 16), 0.0)
    g = tl.load(Sharp + j[:, None] * 64 + col - 16, ok & (col >= 16) & (col < 80), 0.0)
    w = tl.load(WM + i[:, None] * 96 + col - 80, ok & (col >= 80) & (col < 176), 0.0).to(tl.bfloat16)
    v = tl.load(EV + r[:, None] * 36 + col - 176, ok & (col >= 176) & (col < 212), 0.0)
    val = tl.where(col < 16, e, tl.where(col < 80, g, tl.where(col < 176, w, v)))
    tl.store(Val + off, val, valid[:, None])


def native(kt, km, wm, look, sharp, i, j, ek, ev):
    k = torch.cat([MO.Take.apply(kt, j), MO.Take.apply(km, i), ek], -1)
    v = torch.cat([look[j], sharp[j], MO.Take.apply(wm, i), ev], -1)
    k, v = (F.pad(z, (0, 256 - z.shape[-1], 1, 0)) for z in (k, v))
    k[:, 0, 245] = 1
    return k, v


def pack(kt, km, wm, look, sharp, i, j, ek, ev):
    assert (kt.shape[-1], km.shape[-1], wm.shape[-1], look.shape[-1], sharp.shape[-1], ek.shape[-1], ev.shape[-1]) == (
        64,
        128,
        96,
        16,
        64,
        54,
        36,
    )
    assert i.shape == j.shape
    if not kt.is_cuda:
        return native(kt, km, wm, look, sharp, i, j, ek, ev)
    f, e = i.shape
    assert all(z.is_contiguous() for z in (kt, km, wm, look, sharp, i, j, ek, ev))
    key = torch.empty((f, e + 1, 256), dtype=torch.bfloat16, device=kt.device)
    val = torch.empty_like(key)
    _write[(triton.cdiv(f * (e + 1), 8),)](
        kt, km, wm, look, sharp, i, j, ek, ev, key, val, f * (e + 1), e, 8, enable_fp_fusion=False, num_warps=4
    )
    return key, val


def scatter(delta, index, n, dtype):
    out = torch.zeros(n, delta.size(-1), device=delta.device, dtype=torch.float32)
    # Keep the order of observations and frame boundaries. Slice before
    # upcasting so the largest temporary is one 16-frame panel.
    for i, z in zip(index.split(16), delta.split(16), strict=True):
        out.index_add_(0, i.flatten(), z.float().flatten(0, 1))
    return out.to(dtype)


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kt, km, wm, look, sharp, i, j, ek, ev):
        ctx.save_for_backward(i, j)
        ctx.meta = [(q.shape[0], q.dtype) for q in (kt, km, wm)]
        return pack(kt, km, wm, look, sharp, i, j, ek, ev)

    @staticmethod
    def backward(ctx, dk, dv):
        i, j = ctx.saved_tensors
        need = (dk[:, 1:, :64], dk[:, 1:, 64:192], dv[:, 1:, 80:176])
        grad = tuple(
            scatter(z, k, *meta) if enabled else None
            for z, k, meta, enabled in zip(need, (j, i, i), ctx.meta, ctx.needs_input_grad[:3], strict=True)
        )
        return (*grad, None, None, None, None, None, None)


class Panels:
    """Independent rows of the dense reads, sharing draws across rounds."""

    dtype = torch.bfloat16

    def __init__(self, tables, keys, rows, step, recompute=False):
        self.parts = []
        self.recompute = recompute
        self.rows = rows
        self.step = step
        for i in range(0, rows, step):
            inputs = (*tables, *(x[i : i + step] for x in keys))
            self.parts.append(inputs if recompute else Gather.apply(*inputs))

    def attend(self, q):
        def read(x, part):
            k, v = Gather.apply(*part) if self.recompute else part
            return F.scaled_dot_product_attention(x[:, None], k[:, None], v[:, None], scale=1.0)[:, 0]

        out = []
        for x, part in zip(q.split(self.step), self.parts, strict=True):
            if self.recompute and torch.is_grad_enabled():
                out.append(checkpoint(read, x, part, use_reentrant=False, preserve_rng_state=False))
            else:
                out.append(read(x, part))
        return torch.cat(out)


def access(self, h, there, given, bulk, key, contents, asked=None):
    if not isinstance(key, Panels):
        return original(self, h, there, given, bulk, key, contents, asked)
    q = self.pose(h, there, given, bulk).to(key.dtype)
    if asked is not None:
        asked.append(q)
    out = key.attend(q)
    return self.back(out.unflatten(1, (*h.shape[1:3], -1)).flatten(-2))


original = MO.Ask.forward


def end_tables(key, kin, whole, look, sharp, i, j, wa, wb, face, tail, a, b, age, tiles, redo):
    half = lambda z: z.bfloat16()
    ek = torch.cat([wa, wb, half(face), tail], -1)
    ev = torch.cat(
        [
            wa,
            half(a / 10),
            half((a.norm(dim=-1, keepdim=True) + 0.05).log()),
            half(b / 10),
            half(face),
            half(age / 8),
            torch.ones_like(tail[..., :1]),
        ],
        -1,
    )
    tables = tuple(
        z.contiguous()
        for z in (key.flatten(0, 2), kin.flatten(0, 1), whole.flatten(0, 1), look.flatten(0, 2), sharp.flatten(0, 2))
    )
    idx = (i.contiguous(), j.contiguous(), ek.contiguous(), ev.contiguous())
    if tiles == -1 and torch.is_grad_enabled():
        from compact import Bank

        return Bank((*tables[:2], tables[2].float(), *tables[3:]), idx, redo), None
    if tiles == -1 or not tiles or len(i) <= tiles:
        return Gather.apply(*tables, *idx)
    # Whole is produced under autocast. Defer the final rounding of its adjoint until all tiles have contributed.
    return Panels((*tables[:2], tables[2].float(), *tables[3:]), idx, len(i), tiles, redo), None


def install(old, split=False, recompute=False):
    from variants import replacement
    import inspect

    s = inspect.getsource(old)
    a = s.index("            k = torch.cat([Take.apply(")
    b = s.index("        self.drawn = ", a)
    replacement_text = "            k,v=end_tables(key,kin,whole,look,sharp,i,j,wa,wb,face,tail,a,b,age,tiles,redo)\n"
    # When replaying an overlap for the alternate time slicing test.
    changes = [(s[a:b], replacement_text)]
    return replacement(
        old,
        changes,
        end_tables=end_tables,
        tiles=-1 if split == "compact" else (int(os.environ.get("QS_PANEL", "64")) if split else 0),
        redo=recompute,
    )
