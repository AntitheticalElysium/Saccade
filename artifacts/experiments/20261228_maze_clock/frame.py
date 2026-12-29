"""Alternative to heads: do all 95 queries together, retain the physical visibility rule.
One CUDA block owns an output tile, no scatter-add or atomics.
"""

import torch
import triton
import triton.language as tl
from runtime import BLOCK, variants


@triton.jit
def _project(X, WQ, WK, C, S, Z, Delta, DW, ROWS, N: tl.constexpr, B: tl.constexpr, BACK: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, 64)
    q = tl.program_id(1)
    cell = i // 4
    view = cell // N
    index = cell % N
    head = i % 4
    at = ((cell * 3 + q) * 4 + head)[:, None] * 64 + j[None, :]
    to = (((view * 4 + head) * 3 + q) * N + index)[:, None] * 64 + j[None, :]
    w = tl.load(WQ + j) if q == 0 else tl.load(WK + j)
    ok = (i < ROWS)[:, None]
    x = tl.load(X + at, ok, 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1.1920928955078125e-7)
    x = x * inv[:, None]
    ang = cell[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(C + ang, ok, 1.0)
    s = tl.load(S + ang, ok, 0.0)
    if BACK:
        d = tl.load(Z + to, ok, 0.0).to(tl.float32)
        a, b = tl.split(tl.reshape(d, (B, 32, 2)))
        out = tl.reshape(tl.join(a * c + b * s, b * c - a * s), (B, 64))
        grad = out * w[None, :]
        dx = (grad - x * tl.sum(grad * x, 1)[:, None] / 64.0) * inv[:, None]
        tl.store(Delta + at, dx, ok)
        tl.store(DW + (tl.program_id(0) * 2 + q) * 64 + j, tl.sum(out * x, 0))
        if q == 1:
            tl.store(Delta + at + 256, tl.load(Z + to + N * 64, ok, 0.0), ok)
    else:
        val = x * w[None, :]
        a, b = tl.split(tl.reshape(val, (B, 32, 2)))
        tl.store(Z + to, tl.reshape(tl.join(a * c - b * s, b * c + a * s), (B, 64)), ok)
        if q == 1:
            tl.store(Z + to + N * 64, tl.load(X + at + 256, ok, 0.0), ok)


@triton.jit
def _frame(X, Y, Log, D, DX, N: tl.constexpr, B: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    c = tl.arange(0, 64)
    off = i * B + tl.arange(0, B)
    a = tl.arange(0, 128)
    root = X + j * 3 * N * 64
    out = j // 4 * N * 4 * 64 + (j % 4) * 64
    pos = off[:, None] * 64 + c[None, :]
    allpos = a[:, None] * 64 + c[None, :]
    idx = out + off[:, None] * 256 + c[None, :]
    if MODE != 2:
        x = tl.load(root + pos, (off < N)[:, None], 0.0)
        y = tl.load(root + N * 64 + allpos, (a < N)[:, None], 0.0)
        z = tl.load(root + 2 * N * 64 + allpos, (a < N)[:, None], 0.0)
        logits = tl.dot(x, tl.trans(y)) * 0.18033688011112042
        good = (a < N)[None, :] & (((off >= 81) & (off < 90))[:, None] | ((a < 81) | (a >= 90))[None, :])
        if MODE == 0:
            mx = tl.max(tl.where(good, logits, -1.0e20), 1)
            w = tl.where(good, tl.exp2(logits - mx[:, None]), 0.0)
            den = tl.sum(w, 1)
            prod = tl.dot(w.to(tl.bfloat16), z) / den[:, None]
            tl.store(Y + idx, prod, (off < N)[:, None])
            tl.store(Log + j * N + off, mx + tl.log2(den), off < N)
        else:
            saved_norm = tl.load(Log + j * N + off, off < N, 0.0)
            w = tl.where(good, tl.exp2(logits - saved_norm[:, None]), 0.0)
            g = tl.load(D + idx, (off < N)[:, None], 0.0)
            v = tl.load(Y + idx, (off < N)[:, None], 0.0)
            delta = tl.sum(v.to(tl.float32) * g.to(tl.float32), 1)
            dlogits = w * (tl.dot(g, tl.trans(z)) - delta[:, None])
            dq = tl.dot(dlogits.to(tl.bfloat16), y)
            tl.store(DX + j * 3 * N * 64 + pos, dq * 0.125, (off < N)[:, None])
    else:
        x = tl.load(root + allpos, (a < N)[:, None], 0.0)
        y = tl.load(root + N * 64 + pos, (off < N)[:, None], 0.0)
        z = tl.load(root + 2 * N * 64 + pos, (off < N)[:, None], 0.0)
        logits = tl.dot(y, tl.trans(x)) * 0.18033688011112042
        good = (a < N)[None, :] & (((a >= 81) & (a < 90))[None, :] | ((off < 81) | (off >= 90))[:, None])
        saved_norm = tl.load(Log + j * N + a, a < N, 0.0)
        w = tl.where(good, tl.exp2(logits - saved_norm[None, :]), 0.0)
        index = out + a[:, None] * 256 + c[None, :]
        g = tl.load(D + index, (a < N)[:, None], 0.0)
        rv = tl.load(Y + index, (a < N)[:, None], 0.0)
        delta = tl.sum(rv.to(tl.float32) * g.to(tl.float32), 1)
        dlogits = w * (tl.dot(z, tl.trans(g)) - delta[None, :])
        dk = tl.dot(dlogits.to(tl.bfloat16), x)
        dv = tl.dot(w.to(tl.bfloat16), g)
        tl.store(DX + j * 3 * N * 64 + pos + N * 64, dk * 0.125, (off < N)[:, None])
        tl.store(DX + j * 3 * N * 64 + pos + 2 * N * 64, dv, (off < N)[:, None])


class Single(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, qw, kw, ang):
        b, t, n, g, h, d = raw.shape
        assert (
            (n, g, h, d) == (95, 3, 4, 64)
            and raw.dtype == torch.bfloat16
            and raw.is_contiguous()
            and not ang.requires_grad
        )
        r = raw.numel() // 192
        z = raw.new_empty(b * t * h, 3, n, 64)
        c, s = ang.cos().contiguous(), ang.sin().contiguous()
        _project[(triton.cdiv(r, 32), 2)](
            raw, qw, kw, c, s, z, None, None, r, n, 32, False, enable_fp_fusion=False
        )
        out = raw.new_empty(b, t, n, 256)
        ll = out.new_empty(b * t * h, n, dtype=torch.float32)
        _frame[(2, b * t * h)](z, out, ll, None, None, n, 64, 0, num_warps=4)
        ctx.save_for_backward(raw, qw, kw, c, s, z, out, ll)
        return out

    @staticmethod
    def backward(ctx, grad):
        raw, qw, kw, c, s, z, out, ll = ctx.saved_tensors
        r = raw.numel() // 192
        dz = torch.empty_like(z)
        for j in (1, 2):
            _frame[(3, z.shape[0])](z, out, ll, grad.contiguous(), dz, 95, 32, j, num_warps=4)
        dx = torch.empty_like(raw)
        dw = qw.new_empty((triton.cdiv(r, 32), 2, 64))
        _project[(triton.cdiv(r, 32), 2)](
            raw, qw, kw, c, s, dz, dx, dw, r, 95, 32, True, enable_fp_fusion=False
        )
        return dx, *dw.sum(0).unbind(0), None


def forward():
    import inspect

    src = inspect.getsource(BLOCK)
    a = src.index("                q, k, v = self.attn.project(h, ang)")
    b = src.index("            x = mix(a, 2, x)", a)
    return variants.replacement(
        BLOCK,
        [
            (
                src[a:b],
                """                attn=self.attn
                raw=attn.qkv(h).unflatten(-1,(3,4,64))
                a=attn.out(Single.apply(raw,attn.qn.weight,attn.kn.weight,ang))
                new=None
""",
            )
        ],
        Single=Single,
    )
