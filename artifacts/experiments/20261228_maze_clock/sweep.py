"""One exact recurrent pose integration per lane. Built for the optical reference only.
Memory is linear in the number of estimates. The backward includes the effect of turning on later motion.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _walk(
    State, Step, Estimate, Gain, First, Out, DOut, DX, DU, DE, DG, T, WIDTH: tl.constexpr, BACK: tl.constexpr
):
    i = tl.arange(0, WIDTH)
    # All tensors use contiguous layout. The caller passes a full block of lanes or pads it.
    x0 = tl.load(State + i * 3)
    y0 = tl.load(State + i * 3 + 1)
    a0 = tl.load(State + i * 3 + 2)
    x = x0
    y = y0
    a = a0
    dx = tl.full((WIDTH,), 0.0, tl.float32)
    dy = tl.full((WIDTH,), 0.0, tl.float32)
    da = tl.full((WIDTH,), 0.0, tl.float32)
    for s in range(T):
        if BACK:
            t = T - 1 - s
        else:
            t = s
        j = i * T + t
        k = j * 3
        if BACK:
            x = tl.where(t > 0, tl.load(Out + k - 3, t > 0, 0.0), x0)
            y = tl.where(t > 0, tl.load(Out + k - 2, t > 0, 0.0), y0)
            a = tl.where(t > 0, tl.load(Out + k - 1, t > 0, 0.0), a0)
        c = tl.cos(a)
        sn = tl.sin(a)
        f = tl.load(Step + k)
        left = tl.load(Step + k + 1)
        ux = f * c - left * sn
        uy = f * sn + left * c
        mx = x + ux
        my = y + uy
        ma = a + tl.load(Step + k + 2)
        z = tl.load(Gain + j)
        reset = tl.load(First + j).to(tl.int1)
        rx = tl.load(Estimate + k) - mx
        ry = tl.load(Estimate + k + 1) - my
        rel = tl.load(Estimate + k + 2) - ma
        # Principal wrapped angular error. At the antipode the local derivative is undefined.
        ra = rel - 6.283185307179586 * tl.floor((rel + 3.141592653589793) * 0.15915494309189535)
        if BACK:
            wx = tl.where(reset, 0.0, dx + tl.load(DOut + k))
            wy = tl.where(reset, 0.0, dy + tl.load(DOut + k + 1))
            wa = tl.where(reset, 0.0, da + tl.load(DOut + k + 2))
            tl.store(DE + k, z * wx)
            tl.store(DE + k + 1, z * wy)
            tl.store(DE + k + 2, z * wa)
            tl.store(DG + j, rx * wx + ry * wy + ra * wa)
            dx = (1.0 - z) * wx
            dy = (1.0 - z) * wy
            tmp = (1.0 - z) * wa
            da = tmp + ux * dy - uy * dx
            tl.store(DU + k, c * dx + sn * dy)
            tl.store(DU + k + 1, c * dy - sn * dx)
            tl.store(DU + k + 2, tmp)
        else:
            x = tl.where(reset, 0.0, mx + z * rx)
            y = tl.where(reset, 0.0, my + z * ry)
            a = tl.where(reset, 0.0, ma + z * ra)
            tl.store(Out + k, x)
            tl.store(Out + k + 1, y)
            tl.store(Out + k + 2, a)
    if BACK:
        tl.store(DX + i * 3, dx)
        tl.store(DX + i * 3 + 1, dy)
        tl.store(DX + i * 3 + 2, da)


class Walk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prior, step, candidate, gain, first):
        b, t, _ = step.shape
        assert b in (1, 2, 4, 8, 16, 32)
        assert (
            prior.shape == (b, 3)
            and candidate.shape == step.shape
            and first.shape == (b, t)
            and gain.shape == (b, t, 1)
        )
        assert all(v.dtype == torch.float32 for v in (prior, step, candidate, gain))
        y = torch.empty_like(step, memory_format=torch.contiguous_format)
        ins = tuple(u.contiguous() for u in (prior, step, candidate, gain, first))
        _walk[(1,)](
            *ins,
            y,
            None,
            None,
            None,
            None,
            None,
            t,
            b,
            False,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(*ins, y)
        return y

    @staticmethod
    def backward(ctx, g):
        v = ctx.saved_tensors
        b, t, _ = v[1].shape
        grads = tuple(torch.empty_like(q) for q in v[:4])
        _walk[(1,)](*v, g.contiguous(), *grads, t, b, True, num_warps=1, num_stages=1, enable_fp_fusion=False)
        return *grads, None


def plain(prior, step, estimate, gain, first):
    ux, uy, spin = step.unbind(-1)
    x = prior
    out = []
    for t in range(step.shape[1]):
        c = x[:, 2].cos()
        s = x[:, 2].sin()
        loc = x + torch.stack([ux[:, t] * c - uy[:, t] * s, ux[:, t] * s + uy[:, t] * c, spin[:, t]], -1)
        d = estimate[:, t] - loc
        angle = d[:, 2:].sin().atan2(d[:, 2:].cos())
        x = loc + gain[:, t] * torch.cat([d[:, :2], angle], 1)
        x = torch.where(first[:, t, None], 0.0, x)
        out.append(x)
    return torch.stack(out, 1)


def inspect_walk():
    results = []
    for b, t in [(1, 8), (2, 64), (8, 64), (2, 256)]:
        torch.manual_seed(b * t)
        x = torch.randn(b, 3, device="cuda") * 0.5
        u = torch.randn(b, t, 3, device="cuda") * 0.09
        estimate = u.cumsum(1) + x[:, None] + torch.randn_like(u) * 0.3
        estimate[:, ::5, 2] += 6.28318530718
        first = torch.rand(b, t, device="cuda") < 0.013
        first[:1, t // 2] = True
        g = torch.rand(b, t, 1, device="cuda") * 0.4
        v = torch.randn_like(estimate)
        a = tuple(q.requires_grad_(True) for q in (x, u, estimate, g))

        def execute(f):
            y = f(*a, first)
            return (y,) + torch.autograd.grad(y, a, v)

        p = execute(plain)
        z = execute(Walk.apply)
        gaps = [float((q - r).abs().max()) for q, r in zip(p, z)]
        assert max(gaps) < 0.0003, gaps
        results.append([b, t, *gaps])
    return results
