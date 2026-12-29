"""A physical group and a fine group still make two FlashAttention calls.
Build the rounded operands directly. Dispatch their four partial K/V gradients
into the interleaved layout required by the rotary derivative in one write.
"""

from base import torch, M
import triton
import triton.language as tl


@triton.jit
def _cast(Q, K, V, Qp, Kp, Vp, Qg, Kg, Vg, rows, VS: tl.constexpr, T: tl.constexpr, G: tl.constexpr, B: tl.constexpr):
    # 256 columns per position (4 heads x 64). Contiguous in address order.
    flat = tl.program_id(0) * B + tl.arange(0, B)
    i = flat // 256
    c = flat % 256
    ok = i < rows
    frame = i // T
    cell = i % T
    fine = (cell >= 81) & (cell < 81 + G)
    p = ((frame * (T - G)) + tl.where(cell < 81, cell, cell - G)) * 256 + c
    g = (frame * G + cell - 81) * 256 + c
    a = tl.load(Q + flat, ok, 0.0).to(tl.bfloat16)
    b = tl.load(K + flat, ok, 0.0).to(tl.bfloat16)
    v = tl.load(V + i * VS + c, ok, 0.0)
    tl.store(Qp + p, a, ok & ~fine)
    tl.store(Kp + p, b, ok & ~fine)
    tl.store(Vp + p, v, ok & ~fine)
    tl.store(Qg + g, a, ok & fine)
    tl.store(Kg + flat, b, ok)
    tl.store(Vg + flat, v, ok)


@triton.jit
def _read(Z, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, frame, h, j, x, take):
    return tl.load(Z + frame * S0 + h * S1 + j * S2 + x, take, 0.0).to(tl.float32)


@triton.jit
def _merge(
    DQp,
    DKp,
    DVp,
    DQg,
    DKg,
    DVg,
    DQ,
    DK,
    DV,
    Rows,
    T: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    P2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
):
    flat = tl.program_id(0) * B + tl.arange(0, B)
    i = flat // 256
    h = (flat // 64) % 4
    x = flat % 64
    ok = i < Rows
    f = i // T
    j = i % T
    hit = (j >= 81) & (j < 81 + G)
    p = tl.where(j < 81, j, j - G)
    qp = _read(DQp, P0, P1, P2, f, h, p, x, ok & ~hit)
    kp = _read(DKp, P0, P1, P2, f, h, p, x, ok & ~hit)
    vp = _read(DVp, P0, P1, P2, f, h, p, x, ok & ~hit)
    qg = _read(DQg, S0, S1, S2, f, h, j - 81, x, ok & hit)
    kg = _read(DKg, K0, K1, K2, f, h, j, x, ok)
    vg = _read(DVg, K0, K1, K2, f, h, j, x, ok)
    tl.store(DQ + flat, tl.where(hit, qg, qp), ok)
    tl.store(DK + flat, kg + kp, ok)
    tl.store(DV + flat, vg + vp, ok)


class Branch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        b, t, h, n, d = q.shape
        assert h == 4 and d == 64 and M.N == 81 and v.dtype == torch.bfloat16
        assert q.transpose(-2, -3).is_contiguous() and k.transpose(-2, -3).is_contiguous()
        assert v.stride(-1) == 1 and v.stride(-3) == 64 and v.stride(1) == n * v.stride(-2) and v.stride(0) == t * v.stride(1)
        ctx.dtypes = q.dtype, k.dtype, v.dtype
        ctx.sizes = b, t, h, n, d
        rows = b * t * n
        alloc = lambda w: torch.empty((b, t, w, h, d), device=q.device, dtype=v.dtype)
        parts = [alloc(width) for width in (n - 9, n - 9, n - 9, 9, n, n)]
        _cast[(triton.cdiv(rows * 256, 1024),)](q, k, v, *parts, rows, v.stride(-2), n, 9, 1024, num_warps=4)
        return tuple(x.transpose(2, 3) for x in parts)

    @staticmethod
    def backward(ctx, *ds):
        b, t, h, n, d = ctx.sizes
        ps, qs, ks = ds[0].stride(), ds[3].stride(), ds[4].stride()
        assert all(x.stride(-1) == 1 and x.stride(0) == x.stride(1) * t for x in ds)
        assert ds[1].stride() == ps and ds[2].stride() == ps and ds[5].stride() == ks, [y.stride() for y in ds]
        out = [torch.empty((b, t, n, h, d), device=ds[0].device, dtype=ty) for ty in ctx.dtypes]
        rows = b * t * n
        _merge[(triton.cdiv(rows * 256, 1024),)](*ds, *out, rows, n, 9, 1024, *ps[1:4], *qs[1:4], *ks[1:4], num_warps=4)
        return tuple(z.transpose(2, 3) for z in out)


def edits():
    return [
        (
            "                sel = lambda t: torch.cat((t[..., :N, :], t[..., N + G:, :]), -2)\n                new = sel(k), sel(v)",
            "                aa,bb,cc,dd,ee,ff = Branch.apply(q,k,v)\n                new = bb,cc",
        ),
        (
            "                ap, ag = sdpa(sel(q), *new), sdpa(q[..., N:N + G, :], k, v)",
            "                ap, ag = sdpa(aa,bb,cc), sdpa(dd,ee,ff)",
        ),
    ]
