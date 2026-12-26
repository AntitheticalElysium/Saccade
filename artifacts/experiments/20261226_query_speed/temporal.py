"""Two uses of the same temporal keys, with independent FP32 adjoints.

Physical and fine queries use different masks. Their searches, projections
and attenuation still run separately. The stored keys share the rounded input
without accumulating two gradients into one bf16 temporary. Camera keys receive
a separate transform for every viewer. Grid keys can be a sliding view.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from rotating import _turn
from base import MAZE


@triton.jit
def _fold(
    G1,
    G2,
    C,
    S,
    Z,
    T,
    U0: tl.constexpr,
    U1: tl.constexpr,
    U2: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    CAM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    item = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1)
    frame = item // (H * N)
    h = (item // N) % H
    pos = item % N
    ch = tl.arange(0, 32)
    dx = tl.full((BLOCK, 32), 0.0, tl.float32)
    dy = tl.full((BLOCK, 32), 0.0, tl.float32)
    for r in tl.static_range(0, A):
        lag = (r + 1) % A if CAM else r
        seen = frame + lag
        j = (seen * A + A - 1 - lag) * N + pos
        off = ((batch * H + h) * U0 + seen * U1 + ((A - 1 - lag) * N + pos) * U2)[:, None] + 2 * ch[None, :]
        ok = (seen < T)[:, None]
        gx = tl.load(G1 + off, ok, 0.0).to(tl.float32) + tl.load(G2 + off, ok, 0.0).to(tl.float32)
        gy = tl.load(G1 + off + 1, ok, 0.0).to(tl.float32) + tl.load(G2 + off + 1, ok, 0.0).to(tl.float32)
        if CAM:
            at = (batch * T * A * N + j)[:, None] * 32 + ch[None, :]
            co = tl.load(C + at, ok, 1.0)
            si = tl.load(S + at, ok, 0.0)
            dx += co * gx + si * gy
            dy += co * gy - si * gx
        else:
            dx += gx
            dy += gy
    addr = (item + batch * T * H * N)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(Z + addr, tl.reshape(tl.join(dx, dy), (BLOCK, 64)), (frame < T)[:, None])


STRIDED = False


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, w, own=None, past=None):
        b, t, h, n, d = k.shape
        assert d == 64 and k.dtype == torch.float32
        a = 1 + w
        ctx.spec = (b, t, h, n, d, a, past is not None)
        if past is not None:
            theta = torch.cat([past, own[:, :, None]], 2)
            c, s = theta.cos(), theta.sin()
            y = torch.empty((b * h, t, a * n, d), dtype=torch.bfloat16, device=k.device)
            _turn[(triton.cdiv(t * h * n * a, 8), b)](
                k.contiguous(), c, s, y, t, n, h, a, False, 8, num_warps=4, enable_fp_fusion=False
            )
            ctx.save_for_backward(c, s)
        else:
            y = (
                F.pad(k.to(torch.bfloat16).transpose(1, 2), (0, 0, 0, 0, w, 0))
                .unfold(2, a, 1)
                .movedim(-1, 3)
                .flatten(3, 4)
                .flatten(0, 1)
            )
        return y, y.view_as(y)

    @staticmethod
    def backward(ctx, a, b):
        bsz, t, h, n, d, w, cam = ctx.spec
        c, s = ctx.saved_tensors if cam else (None, None)
        out = torch.empty((bsz, t, h, n, d), device=a.device, dtype=torch.float32)
        if not STRIDED or a.stride() != b.stride() or a.stride(-1) != 1:
            a, b = a.contiguous(), b.contiguous()
        _fold[(triton.cdiv(t * h * n, 8), bsz)](
            a, b, c, s, out, t, *a.stride()[:3], n, h, w, cam, 8, num_warps=4, enable_fp_fusion=False
        )
        return out, None, None, None


def changes():
    base = [
        (
            "            def attend(qq, mask):\n                o = F.scaled_dot_product_attention(qq.flatten(0, 1), kw, vw,",
            "            def attend(qq, mask, keys):\n                o = F.scaled_dot_product_attention(qq.flatten(0, 1), keys, vw,",
        ),
        (
            "-2), allowed & physical)\n            ag = attend(qh[..., N:N + G, :], allowed)",
            "-2), allowed & physical, kw)\n            ag = attend(qh[..., N:N + G, :], allowed, kwg)",
        ),
    ]
    if MAZE:
        extra = [
            ("old = pad(k).unfold(2, w, 1)[:, :, :T].movedim(-1, 3)", ""),
            (
                "kw = torch.cat([rope(old, past[:, None]).flatten(3, 4), rope(k, own.unsqueeze(-3)).transpose(1, 2)], 3).flatten(0, 1)",
                "kw,kwg=Pair.apply(k,w,own,past)",
            ),
        ]
    else:
        extra = [
            (
                "kw, vw = pack(k).flatten(0, 1), pack(v).flatten(0, 1)",
                "kw,kwg=Pair.apply(k,w,None,None)\n            vw = pack(v).flatten(0, 1)",
            )
        ]
    return extra + base, dict(Pair=Pair)


def merged():
    # Exploratory. Combining masks changes the summation order of projection gradients.
    imports = [
        (
            "            ap = attend(torch.cat((qh[..., :N, :], qh[..., N + G:, :]), -2), allowed & physical)\n            ag = attend(qh[..., N:N + G, :], allowed)",
            """            fine = ((torch.arange(n,device=h.device)>=N)&(torch.arange(n,device=h.device)<N+G))[:,None]
            mask = allowed & (physical | fine)
            z = self.attn.attend(q, kw.unflatten(0,(B,H)).transpose(1,2),vw.unflatten(0,(B,H)).transpose(1,2), mask.transpose(1,2))
            ap,ag = torch.cat([z[:,:,:N],z[:,:,N+G:]],2),z[:,:,N:N+G]""",
        )
    ]
    return imports
