"""Fewer intermediates when forming every world cell's four questions.

One common projection of the unmodified normalized state. Heads keep their
own weights, temperatures, time preference, abstention and camera terms.
The small radii and clamped gains, plus the result, suffice for the VJP.
"""

import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from base import AS, M


@triton.jit
def _normch(X, Y, Inv, Delta, Out, Rows, Channels: tl.constexpr, SIDE: tl.constexpr, BACK: tl.constexpr, B: tl.constexpr):
    # SIDE=0: four parts of 16, SIDE=1: sixteen parts of 8
    i = tl.program_id(0) * B + tl.arange(0, B)
    if SIDE == 0:
        k = tl.arange(0, 64)
        ch = i[:, None] * Channels + k[None, :]
        y = i[:, None] * 192 + k[None, :]
        ix = i[:, None] * 20 + tl.arange(0, 4)[None, :]
        if not BACK:
            u = tl.load(X + ch, (i < Rows)[:, None], 0.0)
            inv = tl.rsqrt(0.01 + tl.sum(tl.reshape(u * u, (B, 4, 16)), 2))
            val = tl.reshape(tl.reshape(u, (B, 4, 16)) * inv[:, :, None], (B, 64))
        else:
            u = tl.reshape(tl.load(Y + y, (i < Rows)[:, None], 0.0), (B, 4, 16))
            grad = tl.reshape(tl.load(Delta + y, (i < Rows)[:, None], 0.0), (B, 4, 16))
            inv = tl.load(Inv + ix, (i < Rows)[:, None], 0.0)
            val = tl.reshape((grad - tl.sum(grad * u, 2)[:, :, None] * u) * inv[:, :, None], (B, 64))
    else:
        k = tl.arange(0, 128) + 64
        ch = i[:, None] * Channels + k[None, :]
        y = i[:, None] * 192 + k[None, :]
        ix = i[:, None] * 20 + 4 + tl.arange(0, 16)[None, :]
        if not BACK:
            u = tl.load(X + ch, (i < Rows)[:, None], 0.0)
            inv = tl.rsqrt(0.01 + tl.sum(tl.reshape(u * u, (B, 16, 8)), 2))
            val = tl.reshape(tl.reshape(u, (B, 16, 8)) * inv[:, :, None], (B, 128))
        else:
            u = tl.reshape(tl.load(Y + y, (i < Rows)[:, None], 0.0), (B, 16, 8))
            grad = tl.reshape(tl.load(Delta + y, (i < Rows)[:, None], 0.0), (B, 16, 8))
            inv = tl.load(Inv + ix, (i < Rows)[:, None], 0.0)
            val = tl.reshape((grad - tl.sum(grad * u, 2)[:, :, None] * u) * inv[:, :, None], (B, 128))
    if not BACK:
        tl.store(Inv + ix, inv, (i < Rows)[:, None])
        tl.store(Y + y, val, (i < Rows)[:, None])
    else:
        tl.store(Out + ch, val, (i < Rows)[:, None])


@triton.jit
def _coeff(
    X,
    Base,
    Enabled,
    C,
    Fresh,
    Empty,
    Lie,
    Aux,
    DC,
    DF,
    DE,
    DW,
    Out,
    Rows,
    Channels: tl.constexpr,
    Pair: tl.constexpr,
    Wide: tl.constexpr,
    BACK: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    i = idx // 4
    h = idx % 4
    p = tl.arange(0, 32)
    a = tl.arange(0, Wide)
    ok = i < Rows
    proj = i * Channels
    choice = proj[:, None] + 192 + h[:, None] * 20 + p[None, :]
    soft = idx[:, None] * 20 + p[None, :]
    rest = proj + 272 + h
    pose = proj[:, None] + 284 + h[:, None] * Pair + a[None, :]
    valid = ok[:, None] & (p[None, :] < 20)
    live = ok[:, None] & (a[None, :] < Pair)
    if not BACK:
        keep = tl.load(Enabled + p, p < 20, 0).to(tl.int1)
        z = tl.load(X + choice, valid, 0.0) + tl.load(Base + h[:, None] * 20 + p[None, :], valid, 0.0)
        z = tl.where(keep[None, :], z, -float("inf"))
        sharp = tl.load(X + rest, ok, 0.0) + tl.load(Base + 80 + h, ok, 0.0)
        fresh = tl.load(X + rest + 4, ok, 0.0) + tl.load(Base + 84 + h, ok, 0.0)
        zero = tl.load(X + rest + 8, ok, 0.0) + tl.load(Base + 88 + h, ok, 0.0)
        w = tl.exp(z - tl.max(z, 1)[:, None])
        gain = tl.exp(tl.minimum(sharp, 6.0))
        clock = tl.exp(tl.minimum(fresh, 5.0))
        tl.store(C + soft, (w / tl.sum(w, 1)[:, None]) * gain[:, None], valid)
        tl.store(Fresh + idx, clock, ok)
        tl.store(Empty + idx, zero, ok)
        tl.store(Lie + idx[:, None] * Wide + a[None, :], tl.load(X + pose, live, 0.0), ok[:, None])
        tl.store(Aux + idx * 3, gain, ok)
        tl.store(Aux + idx * 3 + 1, tl.where(sharp <= 6.0, 1.0, 0.0), ok)
        tl.store(Aux + idx * 3 + 2, tl.where(fresh <= 5.0, clock, 0.0), ok)
    else:
        weight = tl.load(C + soft, valid, 0.0)
        grad = tl.load(DC + soft, valid, 0.0)
        gain = tl.load(Aux + idx * 3, ok, 1.0)
        ds = tl.sum(grad * weight, 1)
        avg = ds / tl.maximum(gain, 1.0e-30)
        tl.store(Out + choice, weight * (grad - avg[:, None]), valid)
        tl.store(Out + rest, ds * tl.load(Aux + idx * 3 + 1, ok, 0.0), ok)
        tl.store(Out + rest + 4, tl.load(DF + idx, ok, 0.0) * tl.load(Aux + idx * 3 + 2, ok, 0.0), ok)
        tl.store(Out + rest + 8, tl.load(DE + idx, ok, 0.0), ok)
        tl.store(Out + pose, tl.load(DW + idx[:, None] * Wide + a[None, :], live, 0.0), live)


class Form(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm, weight, bias, there, pair, wide):
        n = len(x)
        channels = weight.shape[0]
        s = F.rms_norm(x, (256,), norm, 1e-5)
        raw = F.linear(s, weight)
        assert raw.dtype == torch.float32 and raw.is_contiguous()
        y, inv = x.new_empty(n, 192), x.new_empty(n, 20)
        count, fresh, empty, lie, aux = [x.new_empty(n, 4, *v) for v in [(20,), (), (), (wide,), (3,)]]
        for side in range(2):
            _normch[(triton.cdiv(n, 8),)](raw, y, inv, None, None, n, channels, side, False, 8, enable_fp_fusion=False)
        _coeff[(triton.cdiv(n * 4, 8),)](
            raw,
            bias,
            there,
            count,
            fresh,
            empty,
            lie,
            aux,
            *([None] * 5),
            n,
            channels,
            pair,
            wide,
            False,
            8,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, norm, weight, y, count, inv, aux)
        ctx.meta = pair, wide
        return y, count, fresh, empty, lie

    @staticmethod
    def backward(ctx, dy, dc, df, de, dw):
        x, norm, weight, y, count, inv, aux = ctx.saved_tensors
        n, channels = len(x), len(weight)
        pair, wide = ctx.meta
        with torch.autocast("cuda", enabled=False):
            grad = x.new_empty(n, channels)
            for side in range(2):
                _normch[(triton.cdiv(n, 8),)](
                    None, y, inv, dy.contiguous(), grad, n, channels, side, True, 8, enable_fp_fusion=False
                )
            _coeff[(triton.cdiv(n * 4, 8),)](
                None,
                None,
                None,
                count,
                None,
                None,
                None,
                aux,
                dc.contiguous(),
                df.contiguous(),
                de.contiguous(),
                dw.contiguous(),
                grad,
                n,
                channels,
                pair,
                wide,
                True,
                8,
                enable_fp_fusion=False,
            )
            db = grad[:, 192:284].sum(0)
            ds = grad @ weight
            with torch.enable_grad():
                z = x.detach().requires_grad_(True)
                r = norm.detach().requires_grad_(True)
                s = F.rms_norm(z, (256,), r, 1.0e-5)
                dx, dnorm = torch.autograd.grad(s, (z, r), ds)
            dtype = grad.T @ s.detach()
        return dx, dnorm, dtype, db, None, None, None


original = M.PlaceMemory.ask


def ask(self, x):
    q = self.question
    if (
        (not x.is_cuda and not getattr(self, "emulate", False))
        or not len(x)
        or q._forward_hooks
        or q.P != 20
        or q.D != 192
        or not q.one
        or q.H != 4
        or x.size(-1) != 256
        or q.norm.eps != 1e-5
        or AS.EPS != 1e-2
    ):
        return original(self, x)
    with torch.autocast("cuda", enabled=False):
        bias = torch.cat([v.flatten() for v in (q.lean0, q.sharp0, q.fresh0, q.none0)])
        w = torch.cat([q.wish.weight, q.lean.weight, q.sharp.weight, q.fresh.weight, q.none.weight, self.lie.T])
        wide = 1 << (self.pairs + 1).bit_length()
        return Form.apply(x.float(), q.norm.weight, w, bias, self.fields.there(), self.pairs, wide)


def install(use):
    from variants import replacement

    use(M.PlaceMemory, "ask", ask)
    use(
        M.PlaceMemory,
        "read",
        replacement(
            M.PlaceMemory.read,
            [("checkpoint(self.ask, z, use_reentrant=False) if torch.is_grad_enabled() else self.ask(z)", "self.ask(z)")],
        ),
    )
