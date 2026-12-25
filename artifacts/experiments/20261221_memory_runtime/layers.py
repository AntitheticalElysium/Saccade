"""Deterministic residual injection and RMS normalization fused with adaptive modulation."""

from fast import *
from saccade import fused as FU
import inspect, textwrap


@triton.jit
def _norm(X, Phi, Gamma, Y, Inv, Rows, Stride, T: tl.constexpr, BL: tl.constexpr, BACK: tl.constexpr, Delta):
    r = tl.program_id(0) * BL + tl.arange(0, BL)
    j = tl.arange(0, 256)
    at = r[:, None] * 256 + j[None, :]
    active = (r < Rows)[:, None]
    x = tl.load(X + at, active, 0.0).to(tl.float32)
    sl = r % T
    glimpse = ((sl >= 81) & (sl < 90))[:, None]
    c = (r // T)[:, None] * Stride + j[None, :]
    scale = (
        (
            1.0
            + tl.where(
                glimpse, tl.load(Gamma + c + 256, active, 0.0), tl.load(Phi + c + 256, active, 0.0)
            ).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    if not BACK:
        inv = tl.rsqrt(tl.sum(x * x, 1) / 256 + 1.1920928955078125e-7)
        shift = tl.where(glimpse, tl.load(Gamma + c, active, 0.0), tl.load(Phi + c, active, 0.0)).to(
            tl.float32
        )
        tl.store(Inv + r, inv, r < Rows)
        tl.store(Y + at, x * inv[:, None] * scale + shift, active)
    else:
        d = tl.load(Delta + at, active, 0.0).to(tl.float32) * scale
        inv = tl.load(Inv + r, r < Rows, 0.0)
        z = x * inv[:, None]
        d = (d - z * tl.sum(d * z, 1)[:, None] / 256) * inv[:, None]
        tl.store(Y + at, d, active)


@triton.jit
def _params(X, Inv, D, DP, DG, T: tl.constexpr):
    frame = tl.program_id(0)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    row = tl.arange(0, 128)
    t = frame * T + row
    at = t[:, None] * 256 + col[None, :]
    d = tl.load(D + at, (row < T)[:, None], 0.0).to(tl.float32)
    z = tl.load(X + at, (row < T)[:, None], 0.0).to(tl.float32) * tl.load(Inv + t, row < T, 0.0)[:, None]
    offset = frame * 512 + col
    FU._split_grad(d, row[:, None], DP + offset, DG + offset, 0, 81, 9, T)
    FU._split_grad(d * z, row[:, None], DP + offset, DG + offset, 256, 81, 9, T)


class NormMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, g):
        assert x.is_contiguous() and x.dtype == torch.float32 and p.stride(-2) == g.stride(-2)
        rows = x.numel() // 256
        inv = torch.empty(rows, device=x.device)
        o = torch.empty_like(x, dtype=torch.bfloat16)
        _norm[(triton.cdiv(rows, 8),)](
            x, p, g, o, inv, rows, p.stride(-2), x.shape[-2], 8, False, None, enable_fp_fusion=False
        )
        ctx.save_for_backward(x, p, g, inv)
        return o

    @staticmethod
    def backward(ctx, d):
        x, p, g, inv = ctx.saved_tensors
        d = d.contiguous()
        rows = x.numel() // 256
        da, dp, dg = torch.empty_like(x), p.new_empty(p.shape), g.new_empty(g.shape)
        _norm[(triton.cdiv(rows, 8),)](
            x, p, g, da, inv, rows, p.stride(-2), x.shape[-2], 8, True, d, enable_fp_fusion=False
        )
        _params[(x.size(0) * x.size(1), 8)](x, inv, d, dp, dg, x.shape[-2], enable_fp_fusion=False)
        return da, dp, dg


@triton.jit
def _inject(X, Reduced, Gate, Y, Count, T: tl.constexpr, BS: tl.constexpr):
    offs = tl.program_id(0) * BS + tl.arange(0, BS)
    token = (offs // 256) % T
    sel = (token <= 62) & (token != 31)
    pos = ((offs // (T * 256)) * 62 + token - (token > 31).to(tl.int32)) * 256 + offs % 256
    old = tl.load(X + offs, offs < Count, 0.0).to(tl.float32)
    value = tl.load(Reduced + pos, sel & (offs < Count), 0.0).to(tl.float32)
    weight = tl.load(Gate + offs % 256)
    tl.store(Y + offs, old + value * weight, offs < Count)


@triton.jit
def _inject_back(Delta, R, Gate, DR, DG, T: tl.constexpr, FRAMES: tl.constexpr):
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    lane = tl.program_id(1) * 32 + tl.arange(0, 32)
    at = (row // 62 * T + row % 62 + (row % 62 >= 31).to(tl.int32))[:, None] * 256 + lane[None, :]
    ok = (row < FRAMES * 62)[:, None]
    g = tl.load(Delta + at, ok, 0.0).to(tl.float32)
    ix = row[:, None] * 256 + lane[None, :]
    x = tl.load(R + ix, ok, 0.0).to(tl.float32)
    weight = tl.load(Gate + lane)
    tl.store(DR + ix, g * weight[None, :], ok)
    tl.store(DG + tl.program_id(0) * 256 + lane, tl.sum(x * g, 0))


class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, reduced, g):
        ctx.save_for_backward(reduced, g)
        ctx.t = x.size(-2)
        out = torch.empty_like(x)
        _inject[(triton.cdiv(x.numel(), 1024),)](
            x, reduced, g, out, x.numel(), ctx.t, 1024, enable_fp_fusion=False
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        y, g = ctx.saved_tensors
        dst = torch.empty_like(y)
        blocks = triton.cdiv(y.numel() // 256, 64)
        row = torch.empty((blocks, 256), device=g.device)
        _inject_back[(blocks, 8)](grad.contiguous(), y, g, dst, row, ctx.t, y.shape[0] * y.shape[1])
        return grad, dst, row.sum(0)


native = M.PlaceMemory.inject


def inject(self, i, x, r):
    # The calibrated 62-slot reader has no injection on unmatched positions or glimpse tokens.
    if not (x.shape[2] > 90 and x.is_contiguous() and x.dtype == torch.float32 and x.shape[-1] == 256):
        return native(self, i, x, r)
    reduced = self.read_in[i](torch.cat([r[:, :, :31], r[:, :, 32:63]], 2))
    return Residual.apply(x, reduced, self.gate[i])


def change():
    assert np.array_equal(S, np.r_[0:31, 32:63])
    M.PlaceMemory.inject = inject


def norm():
    src = textwrap.dedent(inspect.getsource(M.Block.forward))
    src = src.replace("mix(self.n1(x), 0)", "Nm.apply(x,p[...,:W*2],g[...,:W*2])")
    src = src.replace("mix(self.n2(x), 3)", "Nm.apply(x,p[...,3*W:5*W],g[...,3*W:5*W])")
    assert src.count("Nm.apply") == 2
    env = dict(vars(M), Nm=NormMix)
    exec(compile(src, "<rms modulation>", "exec"), env)
    M.Block.forward = env["forward"]
