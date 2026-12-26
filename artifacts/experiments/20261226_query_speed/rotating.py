"""Fused, window-relative RoPE for the camera.

Craftax can rotate each token once. The camera needs a different angle
for a remembered token as seen by *each* observing frame. Construct that
window directly from the source keys. No change to camera geometry.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _turn(K, C, Sine, Out, L, N: tl.constexpr, H: tl.constexpr, A: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
    # input [B,L,H,N,64], cos and sin [B,L,A,N,32].
    # result [B,H,L,A,N,64] with no previous position at the left edge.
    item = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 32)
    size = L * N
    if not BACK:
        window = L * A * N
        bh = item // window
        h = bh % H
        f = (item // (N * A)) % L
        past = A - 1 - (item // N) % A
        src = f - past
        k = ((bh // H * L + src) * H + h) * N + item % N
        # The second grid dimension selects the stream.
        valid = item < H * window
        batch = tl.program_id(1)
        k += batch * L * H * N
        phase = (batch * window + item % window)[:, None] * 32 + pair[None, :]
        offset = k[:, None] * 64 + (pair[None, :] * 2)
        see = (valid & (src >= 0))[:, None]
        a = tl.load(K + offset, see, 0.0).to(tl.float32)
        b = tl.load(K + offset + 1, see, 0.0).to(tl.float32)
        c = tl.load(C + phase, valid[:, None], 1.0)
        s = tl.load(Sine + phase, valid[:, None], 0.0)
        z = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (BLOCK, 64))
        off = (item + batch * H * window)[:, None] * 64 + tl.arange(0, 64)[None, :]
        tl.store(Out + off, z, valid[:, None])
    else:
        f = item // (H * N)
        h = (item // N) % H
        b0 = tl.program_id(1)
        u = item % N
        xa = tl.full((BLOCK, 32), 0.0, tl.float32)
        xb = tl.full((BLOCK, 32), 0.0, tl.float32)
        for lag in tl.static_range(1, A + 1):
            distance = lag % A
            dest = f + distance
            valid = dest < L
            token = (dest * A + (A - 1 - distance)) * N + u
            offset = ((b0 * H + h) * L * A * N + token)[:, None] * 64 + 2 * pair[None, :]
            phase = (b0 * L * A * N + token)[:, None] * 32 + pair[None, :]
            a = tl.load(K + offset, valid[:, None], 0.0).to(tl.float32)
            b = tl.load(K + offset + 1, valid[:, None], 0.0).to(tl.float32)
            c = tl.load(C + phase, valid[:, None], 1.0)
            s = tl.load(Sine + phase, valid[:, None], 0.0)
            aa = (a * c + b * s).to(Out.dtype.element_ty).to(tl.float32)
            bb = (b * c - a * s).to(Out.dtype.element_ty).to(tl.float32)
            xa = (xa + aa).to(Out.dtype.element_ty).to(tl.float32)
            xb = (xb + bb).to(Out.dtype.element_ty).to(tl.float32)
        off = (item + b0 * H * size)[:, None] * 64 + tl.arange(0, 64)[None, :]
        tl.store(Out + off, tl.reshape(tl.join(xa, xb), (BLOCK, 64)), (f < L)[:, None])


class CameraKeys(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, own, past):
        assert k.shape[-1] == 64 and not own.requires_grad and not past.requires_grad
        b, t, h, n, d = k.shape
        a = 1 + past.shape[2]
        assert own.shape == (b, t, n, 32) and past.shape == (b, t, a - 1, n, 32)
        z = torch.cat([past, own[:, :, None]], 2)
        c, s = z.cos(), z.sin()
        out = k.new_empty((b * h, t, a * n, d))
        _turn[(triton.cdiv(t * h * n * a, 8), b)](
            k.contiguous(), c, s, out, t, n, h, a, False, 8, num_warps=4, enable_fp_fusion=False
        )
        ctx.save_for_backward(c, s)
        ctx.shape = (b, t, h, n, d, a)
        return out

    @staticmethod
    def backward(ctx, g):
        c, s = ctx.saved_tensors
        b, t, h, n, d, a = ctx.shape
        out = g.new_empty((b, t, h, n, d))
        _turn[(triton.cdiv(t * h * n, 8), b)](g.contiguous(), c, s, out, t, n, h, a, True, 8, num_warps=4, enable_fp_fusion=False)
        return out, None, None


def rotary_edits():
    return [
        (
            "kw = torch.cat([rope(old, past[:, None]).flatten(3, 4), rope(k, own.unsqueeze(-3)).transpose(1, 2)], 3).flatten(0, 1)",
            "kw = CameraKeys.apply(k, own, past) if k.is_cuda and k.shape[-1] == 64 else torch.cat([rope(old, past[:, None]).flatten(3, 4), rope(k, own.unsqueeze(-3)).transpose(1, 2)],3).flatten(0,1)",
        ),
        (
            "old = pad(k).unfold(2, w, 1)[:, :, :T].movedim(-1, 3)",
            "old = None if k.is_cuda and k.shape[-1]==64 else pad(k).unfold(2,w,1)[:, :,:T].movedim(-1,3)",
        ),
    ], dict(CameraKeys=CameraKeys)
