"""One causal camera window. Keys rotate in each asking view, values are shared over windows.

The 9 current fine tokens are visible only to the 9 current fine queries. All eligible past
tokens remain visible to both sets. The backward pass gathers all uses of an observation.
"""

import torch
import triton
import triton.language as tl

from runtime import FU


@triton.jit
def _ahead(X, Z, WQ, WK, C, S, OX, OK, OV, DW, T, N: tl.constexpr, B: tl.constexpr, BACK: tl.constexpr):
    # output q,v [B,H,T,N,D], k [B,T,H,N,D] for the existing relative key rotation.
    base = tl.program_id(1)
    g = tl.program_id(2)
    i = tl.program_id(0) * B + tl.arange(0, B)
    frame = i // (N * 4)
    tok = i // 4 % N
    head = i % 4
    j = tl.arange(0, 64)
    p = tl.arange(0, 32)
    sel = (base * T + frame) * N + tok
    off = ((sel * 3 + g) * 4 + head)[:, None] * 64 + j[None, :]
    q = ((base * 4 + head) * T * N + frame * N + tok)[:, None] * 64 + j[None, :]
    k = (((base * T + frame) * 4 + head) * N + tok)[:, None] * 64 + j[None, :]
    at = sel[:, None] * 32 + p[None, :]
    ok = (frame < T)[:, None]
    x = tl.load(X + off, ok, 0.0).to(tl.float32)
    if g == 0:
        w = tl.load(WQ + j)
    else:
        w = tl.load(WK + j)
    z = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1.1920928955078125e-7)
    normal = x * z[:, None]
    if BACK:
        if g == 0:
            y = tl.load(OX + q, ok, 0.0).to(tl.float32)
            a, b = tl.split(tl.reshape(y, (B, 32, 2)))
            co = tl.load(C + at, ok, 1.0)
            si = tl.load(S + at, ok, 0.0)
            d = tl.reshape(tl.join(a * co + b * si, b * co - a * si), (B, 64))
            val = tl.load(OV + q, ok, 0.0)
            tl.store(Z + off + 512, val, ok)
        else:
            d = tl.load(OK + k, ok, 0.0).to(tl.float32)
        m = d * w[None, :]
        dx = (m - normal * (tl.sum(m * normal, 1) / 64.0)[:, None]) * z[:, None]
        tl.store(Z + off, dx, ok)
        tl.store(
            DW + ((base * tl.num_programs(0) + tl.program_id(0)) * 2 + g) * 64 + j, tl.sum(d * normal, 0)
        )
    else:
        y = normal * w[None, :]
        if g == 0:
            a, b = tl.split(tl.reshape(y, (B, 32, 2)))
            co = tl.load(C + at, ok, 1.0)
            si = tl.load(S + at, ok, 0.0)
            d = tl.reshape(tl.join(a * co - b * si, b * co + a * si), (B, 64))
            tl.store(OX + q, d, ok)
            val = tl.load(X + off + 512, ok, 0.0)
            tl.store(OV + q, val, ok)
        else:
            tl.store(OK + k, y, ok)


class CameraHeads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, qw, kw, ang):
        b, t, n, _, h, d = raw.shape
        assert raw.is_contiguous() and h == 4 and d == 64 and not ang.requires_grad
        q = raw.new_empty((b, h, t, n, d))
        k = raw.new_empty((b, t, h, n, d), dtype=torch.float32)
        v = torch.empty_like(q)
        c = ang.cos().contiguous()
        s = ang.sin().contiguous()
        ctx.grid = (triton.cdiv(t * n * h, 32), b, 2)
        _ahead[ctx.grid](
            raw, None, qw, kw, c, s, q, k, v, None, t, n, 32, False, num_warps=4, enable_fp_fusion=False
        )
        ctx.save_for_backward(raw, qw, kw, c, s)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        raw, qw, kw, c, s = ctx.saved_tensors
        b, t, n = raw.shape[:3]
        dx = torch.empty_like(raw)
        dw = qw.new_empty((b, ctx.grid[0], 2, 64))
        _ahead[ctx.grid](
            raw,
            dx,
            qw,
            kw,
            c,
            s,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            dw,
            t,
            n,
            32,
            True,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return dx, *dw.sum((0, 1)).unbind(), None


@triton.jit
def _time(
    Q,
    K,
    V,
    Valid,
    Y,
    L,
    DO,
    DQ,
    Z,
    T,
    N: tl.constexpr,
    MQ: tl.constexpr,
    NK: tl.constexpr,
    BACK: tl.constexpr,
):
    # A grid tile owns one query group in one frame and one head.
    f = tl.program_id(1)
    stream = f // (T * 4)
    t = f % T
    ch = tl.arange(0, 64)
    i = tl.program_id(0) * MQ + tl.arange(0, MQ)
    first = (f * N + i)[:, None] * 64 + ch[None, :]
    dst = (((stream * T + t) * N + i) * 4 + f // T % 4)[:, None] * 64 + ch[None, :]
    q = tl.load(Q + first, (i < N)[:, None], 0.0)
    acc = tl.full((MQ, 64), 0.0, tl.float32)
    if BACK:
        log = tl.load(L + f * N + i, i < N, 0.0)
        dy = tl.load(DO + dst, (i < N)[:, None], 0.0)
        y = tl.load(Y + dst, (i < N)[:, None], 0.0)
        z = tl.sum(y.to(tl.float32) * dy.to(tl.float32), 1)
        tl.store(Z + f * N + i, z, i < N)
    else:
        best = tl.full((MQ,), -1.0e20, tl.float32)
        mass = tl.full((MQ,), 0.0, tl.float32)
    glimpse = (i >= 81) & (i < 90)
    for j in range(0, 5 * N, NK):
        ix = j + tl.arange(0, NK)
        vk = tl.load(Valid + (stream * T + t) * 5 + ix // N, ix < 5 * N, 0).to(tl.int1)
        eligible = vk & (ix < 5 * N)
        hide = (ix >= 4 * N + 81) & (ix < 4 * N + 90)
        accept = eligible[None, :] & (~hide[None, :] | glimpse[:, None])
        k = tl.load(K + (f * 5 * N + ix)[:, None] * 64 + ch[None, :], (ix < 5 * N)[:, None], 0.0)
        v = tl.load(V + ((f - 4) * N + ix)[:, None] * 64 + ch[None, :], eligible[:, None], 0.0)
        qk = tl.dot(q, tl.trans(k)) * 0.18033688011112042
        if BACK:
            p = tl.where(accept, tl.exp2(qk - log[:, None]), 0.0)
            dw = tl.dot(dy, tl.trans(v))
            dz = (p * (dw - z[:, None])).to(tl.bfloat16)
            acc = tl.dot(dz, k, acc)
        else:
            logits = tl.where(accept, qk, -1.0e20)
            cur = tl.maximum(tl.max(logits, 1), best)
            p = tl.where(accept, tl.exp2(logits - cur[:, None]), 0.0)
            down = tl.exp2(best - cur)
            mass = mass * down + tl.sum(p, 1)
            acc = tl.dot(p.to(tl.bfloat16), v, acc * down[:, None])
            best = cur
    if BACK:
        tl.store(DQ + first, acc * 0.125, (i < N)[:, None])
    else:
        tl.store(Y + dst, acc / mass[:, None], (i < N)[:, None])
        tl.store(L + f * N + i, best + tl.log2(mass), i < N)


@triton.jit
def _backwards(
    Q, K, V, Valid, L, DO, Z, Cos, Sin, DK, DV, T, N: tl.constexpr, NS: tl.constexpr, BQ: tl.constexpr
):
    # Each stored row receives its own gradient exactly once.
    f = tl.program_id(1)
    stream = f // (T * 4)
    t = f % T
    h = f // T % 4
    ch = tl.arange(0, 64)
    j = tl.program_id(0) * NS + tl.arange(0, NS)
    ax = tl.arange(0, 32)
    item = (f * N + j)[:, None] * 64 + ch[None, :]
    v = tl.load(V + item, (j < N)[:, None], 0.0)
    dvalue = tl.full((NS, 64), 0.0, tl.float32)
    dk = tl.full((NS, 64), 0.0, tl.float32)
    for r in range(0, 5):
        # Add earlier keys in the same order as Pair.backward.
        lag = (r + 1) % 5
        target = f + lag
        block = stream * T + t + lag
        visible = tl.load(Valid + block * 5 + 4 - lag, t + lag < T, 0).to(tl.int1)
        shift = (4 - lag) * N + j
        at = (target * 5 * N + shift)[:, None] * 64 + ch[None, :]
        k = tl.load(K + at, ((j < N) & visible)[:, None], 0.0)
        bad = (j >= 81) & (j < 90) & (lag == 0)
        drow = tl.full((NS, 64), 0.0, tl.float32)
        dv = tl.full((NS, 64), 0.0, tl.float32)
        for start in range(0, N, BQ):
            i = start + tl.arange(0, BQ)
            allowed = (i < N) & visible
            qid = target * N + i
            oi = ((block * N + i) * 4 + h)[:, None] * 64 + ch[None, :]
            q = tl.load(Q + qid[:, None] * 64 + ch[None, :], allowed[:, None], 0.0)
            dy = tl.load(DO + oi, allowed[:, None], 0.0)
            log = tl.load(L + qid, allowed, 0.0)
            z = tl.load(Z + qid, allowed, 0.0)
            keep = allowed[None, :] & (~bad[:, None] | ((i >= 81) & (i < 90))[None, :])
            p = tl.where(keep, tl.exp2(tl.dot(k, tl.trans(q)) * 0.18033688011112042 - log[None, :]), 0.0)
            dv = tl.dot(p.to(tl.bfloat16), dy, dv)
            dw = tl.dot(v, tl.trans(dy))
            ds = (p * (dw - z[None, :])).to(tl.bfloat16)
            drow = tl.dot(ds, q, drow)
        dvalue += dv
        # Undo that particular asking frame's rotation before accumulating.
        angle = (block * 5 * N + shift)[:, None] * 32 + ax[None, :]
        co = tl.load(Cos + angle, ((j < N) & visible)[:, None], 1.0)
        si = tl.load(Sin + angle, ((j < N) & visible)[:, None], 0.0)
        a, b = tl.split(tl.reshape(drow, (NS, 32, 2)))
        dk += tl.reshape(tl.join(a * co + b * si, b * co - a * si), (NS, 64))
    off = (((stream * T + t) * 4 + h) * N + j)[:, None] * 64 + ch[None, :]
    tl.store(DK + off, dk * 0.125, (j < N)[:, None])
    tl.store(DV + item, dvalue, (j < N)[:, None])


class Attend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ok, own, past):
        import rotating

        b, h, t, n, d = q.shape
        assert h == 4 and d == 64 and n == 95
        assert past.shape[2] == 4 and ok.is_contiguous()
        valid = ok.to(torch.int8)
        theta = torch.cat([past, own[:, :, None]], 2)
        c, s = theta.cos(), theta.sin()
        kw = q.new_empty((b * h, t, n * 5, d))
        rotating._turn[(triton.cdiv(t * h * n * 5, 8), b)](
            k, c, s, kw, t, n, h, 5, False, 8, num_warps=4, enable_fp_fusion=False
        )
        y = q.new_empty((b, t, n, h, d))
        inv = q.new_empty((b * h, t, n), dtype=torch.float32)
        _time[(triton.cdiv(n, 64), b * h * t)](
            q, kw, v, valid, y, inv, None, None, None, t, n, 64, 64, False, num_warps=4, num_stages=2
        )
        ctx.save_for_backward(q, kw, v, valid, y, inv, c, s)
        return y

    @staticmethod
    def backward(ctx, grad):
        q, kw, v, valid, y, inv, c, s = ctx.saved_tensors
        b, h, t, n, d = q.shape
        dy = grad.contiguous()
        dq, dv = torch.empty_like(q), torch.empty_like(v)
        dk = q.new_empty((b, t, h, n, d), dtype=torch.float32)
        delta = torch.empty_like(inv)
        _time[(triton.cdiv(n, 64), b * t * h)](
            q, kw, v, valid, y, inv, dy, dq, delta, t, n, 64, 64, True, num_warps=4, num_stages=2
        )
        _backwards[(triton.cdiv(n, 32), b * t * h)](
            q, kw, v, valid, inv, dy, delta, c, s, dk, dv, t, n, 32, 64, num_warps=4, num_stages=2
        )
        return dq, dk, dv, None, None, None


def enable(fallback):
    def attend(self, h, ang, win=None, cache=None, phys=None, cur=None):
        if win is None or not FU.bf16_autocast(h) or ang[0].requires_grad or ang[1].requires_grad:
            return fallback(self, h, ang, win, cache, phys, cur)
        own, past, at = ang
        att = self.attn
        raw = att.qkv(h).unflatten(-1, (3, 4, 64))
        q, k, v = CameraHeads.apply(raw, att.qn.weight, att.kn.weight, own)
        y = Attend.apply(q, k, v, win[1].contiguous(), own, past)
        return att.out(y.flatten(-2)), (k, v.transpose(1, 2), at)

    return attend
