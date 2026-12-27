"""Fuse normalization, spatial RoPE and the physical/glimpse split for the batched path only."""

import torch
import triton
import triton.language as tl

from runtime import BLOCK, variants

OLD = BLOCK


@triton.jit
def _joint(
    X,
    WQ,
    WK,
    C,
    S,
    QP,
    KP,
    VP,
    QG,
    KG,
    VG,
    DX,
    DW,
    rows,
    N: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    P2: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    G2: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    grp = tl.program_id(1)
    token = i // 4
    head = i % 4
    frame = token // N
    cell = token % N
    isfine = (cell >= 81) & (cell < 90)
    phys = tl.where(cell >= 90, cell - 9, cell)
    ok = (i < rows)[:, None]
    fine = ok & isfine[:, None]
    coarse = ok & (~isfine)[:, None]
    j = tl.arange(0, 64)
    slot = ((token * 3 + grp) * 4 + head)[:, None] * 64 + j[None, :]
    x = tl.load(X + slot, ok, 0.0).to(tl.float32)
    iw = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1.1920928955078125e-7)
    norm = x * iw[:, None]
    if grp == 0:
        w = tl.load(WQ + j)
    else:
        w = tl.load(WK + j)
    ph = token[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(C + ph, ok, 1.0)
    s = tl.load(S + ph, ok, 0.0)
    ip = (frame * P0 + head * P1 + phys * P2)[:, None] + j[None, :]
    ig = (frame * G0 + head * G1 + (cell - 81) * G2)[:, None] + j[None, :]
    ia = (frame * A0 + head * A1 + cell * A2)[:, None] + j[None, :]
    if BACK:
        if grp == 0:
            q0 = tl.load(QP + ip, coarse, 0.0).to(tl.float32)
            q1 = tl.load(QG + ig, fine, 0.0).to(tl.float32)
            d = tl.where(isfine[:, None], q1, q0)
            v0 = tl.load(VP + ip, coarse, 0.0).to(tl.float32)
            v1 = tl.load(VG + ia, ok, 0.0).to(tl.float32)
            tl.store(DX + slot + 512, v1 + v0, ok)
        else:
            k0 = tl.load(KP + ip, coarse, 0.0).to(tl.float32)
            k1 = tl.load(KG + ia, ok, 0.0).to(tl.float32)
            d = k1 + k0
        a, b = tl.split(tl.reshape(d, (B, 32, 2)))
        grad = tl.reshape(tl.join(a * c + b * s, b * c - a * s), (B, 64))
        dn = grad * w[None, :]
        dx = (dn - norm * (tl.sum(dn * norm, 1) / 64.0)[:, None]) * iw[:, None]
        tl.store(DX + slot, dx, ok)
        tl.store(DW + (tl.program_id(0) * 2 + grp) * 64 + j, tl.sum(grad * norm, 0))
    else:
        v = norm * w[None, :]
        a, b = tl.split(tl.reshape(v, (B, 32, 2)))
        y = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (B, 64))
        if grp == 0:
            tl.store(QP + ip, y, coarse)
            tl.store(QG + ig, y, fine)
        else:
            z = tl.load(X + slot + 256, ok, 0.0)
            tl.store(VP + ip, z, coarse)
            tl.store(VG + ia, z, ok)
            tl.store(KP + ip, y, coarse)
            tl.store(KG + ia, y, ok)


def call(raw, qw, kw, c, s, items, d=None, dw=None):
    b, t, n, g, h, ch = raw.shape
    assert (g, h, ch) == (3, 4, 64) and raw.is_contiguous() and raw.dtype == torch.bfloat16
    assert all(v.stride(-1) == 1 and v.stride(0) == v.stride(1) * t for v in items)
    ps, gs, ks = (items[i].stride()[1:4] for i in [0, 3, 4])
    assert all(items[k].stride()[1:4] == ps for k in (1, 2)) and items[5].stride()[1:4] == ks
    _joint[(triton.cdiv(b * t * n * h, 32), 2)](
        raw,
        qw,
        kw,
        c,
        s,
        *items,
        d,
        dw,
        b * t * n * h,
        n,
        32,
        d is not None,
        *ps,
        *gs,
        *ks,
        num_warps=4,
        enable_fp_fusion=False,
    )


class Heads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, qw, kw, ang):
        b, t, n, _, h, d = raw.shape
        assert not ang.requires_grad
        c, s = ang.cos().contiguous(), ang.sin().contiguous()
        out = [raw.new_empty((b, t, width, h, d)).transpose(2, 3) for width in (n - 9,) * 3 + (9, n, n)]
        call(raw, qw, kw, c, s, out)
        ctx.save_for_backward(raw, qw, kw, c, s)
        return tuple(out)

    @staticmethod
    def backward(ctx, *grad):
        raw, qw, kw, c, s = ctx.saved_tensors
        dw = qw.new_empty((triton.cdiv(raw.numel() // 192, 32), 2, 64))
        dx = torch.empty_like(raw)
        call(raw, qw, kw, c, s, grad, dx, dw)
        return dx, *dw.sum(0).unbind(0), None


def forward():
    return variants.replacement(
        OLD,
        [
            (
                """                q, k, v = self.attn.project(h, ang)
                sel = lambda t: torch.cat((t[..., :N, :], t[..., N + G:, :]), -2)
                new = sel(k), sel(v)""",
                """                attn=self.attn
                raw=attn.qkv(h).unflatten(-1,(3,attn.H,attn.hd))
                qp,kp,vp,qg,kg,vg=Heads.apply(raw,attn.qn.weight,attn.kn.weight,ang)
                new=kp,vp""",
            ),
            (
                "                ap, ag = sdpa(sel(q), *new), sdpa(q[..., N:N + G, :], k, v)",
                "                ap,ag=sdpa(qp,kp,vp),sdpa(qg,kg,vg)",
            ),
        ],
        Heads=Heads,
    )
