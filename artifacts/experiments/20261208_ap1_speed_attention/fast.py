"""Experimental AP1 attention. Import and call install() in a disposable process."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from saccade import model as M

NATIVE_PROJECT = M.Attention.project
NATIVE_TIME = M.Block.dense_time
ROWS = 32
STRICT_NUMERICS = False


@triton.jit
def _norm_rotary(X, WQ, WK, Cos, Sin, Q, K, rows, H: tl.constexpr,
                 D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1)
    token = i // H
    slot = (token * 3 + group) * H + i % H
    col = tl.arange(0, D)
    mask = i[:, None] < rows
    x = tl.load(X + slot[:, None] * D + col[None, :], mask, other=0.).to(tl.float32)
    if group == 0:
        w = tl.load(WQ + col)
    else:
        w = tl.load(WK + col)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + 1.1920928955078125e-7)
    normalized = (x * inv[:, None]) * w[None, :]
    a, b = tl.split(tl.reshape(normalized, (BLOCK, D // 2, 2)))
    phase = token[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
    c = tl.load(Cos + phase, mask, other=1.)
    s = tl.load(Sin + phase, mask, other=0.)
    y = tl.reshape(tl.join(a * c - b * s, a * s + b * c), (BLOCK, D))
    dst = i[:, None] * D + col[None, :]
    if group == 0:
        tl.store(Q + dst, y, mask)
    else:
        tl.store(K + dst, y, mask)


@triton.jit
def _norm_rotary_backward(X, WQ, WK, Cos, Sin, DQ, DK, DV, DX, DW, rows,
                          H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1)
    token = i // H
    slot = (token * 3 + group) * H + i % H
    col = tl.arange(0, D)
    mask = i[:, None] < rows
    raw = slot[:, None] * D + col[None, :]
    do = i[:, None] * D + col[None, :]
    x = tl.load(X + raw, mask, other=0.).to(tl.float32)
    if group == 0:
        w = tl.load(WQ + col)
        dy = tl.load(DQ + do, mask, other=0.).to(tl.float32)
        dv = tl.load(DV + do, mask, other=0.)
        tl.store(DX + raw + 2 * H * D, dv, mask)
    else:
        w = tl.load(WK + col)
        dy = tl.load(DK + do, mask, other=0.).to(tl.float32)
    a, b = tl.split(tl.reshape(dy, (BLOCK, D // 2, 2)))
    phase = token[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
    c = tl.load(Cos + phase, mask, other=1.)
    s = tl.load(Sin + phase, mask, other=0.)
    grad = tl.reshape(tl.join(a * c + b * s, b * c - a * s), (BLOCK, D))
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + 1.1920928955078125e-7)
    norm = x * inv[:, None]
    dn = grad * w[None, :]
    dx = (dn - norm * (tl.sum(dn * norm, 1) / D)[:, None]) * inv[:, None]
    tl.store(DX + raw, dx, mask)
    tl.store(DW + (tl.program_id(0) * 2 + group) * D + col, tl.sum(grad * norm, 0))


class NormalizedRotary(torch.autograd.Function):
    """Preserve the FP32 CUDA RMSNorm and rotary math. Strict mode keeps the SDPA cast site."""

    @staticmethod
    def forward(ctx, raw, q_weight, k_weight, angles):
        heads, width = raw.shape[-2:]
        rows = raw.numel() // (3 * width)
        shape = (*raw.shape[:-3], heads, width)
        dtype = torch.float32 if STRICT_NUMERICS else raw.dtype
        q = raw.new_empty(shape, dtype=dtype)
        k = raw.new_empty(shape, dtype=dtype)
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        _norm_rotary[(triton.cdiv(rows, ROWS), 2)](
            raw, q_weight, k_weight, cos, sin, q, k, rows, heads, width, ROWS,
            num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(raw, q_weight, k_weight, cos, sin)
        return q, k, raw[..., 2, :, :]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        raw, q_weight, k_weight, cos, sin = ctx.saved_tensors
        heads, width = raw.shape[-2:]
        rows = raw.numel() // (3 * width)
        grid = (triton.cdiv(rows, ROWS), 2)
        dx = torch.empty_like(raw)
        dw = q_weight.new_empty((*grid, width))
        _norm_rotary_backward[grid](
            raw, q_weight, k_weight, cos, sin, dq.contiguous(), dk.contiguous(), dv.contiguous(),
            dx, dw, rows, heads, width, ROWS, num_warps=4, enable_fp_fusion=False)
        dqw, dkw = dw.sum(0).unbind()
        return dx, dqw, dkw, None


def project(attn, h, ang):
    if (h.ndim != 4 or h.shape[1] < 2 or not h.is_cuda or
            not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16 or
            ang.requires_grad or attn.hd != 64 or attn.qn.eps is not None or attn.kn.eps is not None):
        return NATIVE_PROJECT(attn, h, ang)
    qkv = attn.qkv(h).unflatten(-1, (3, attn.H, attn.hd))
    assert qkv.is_contiguous() and ang.shape[:-1] == h.shape[:-1]
    heads = NormalizedRotary.apply(qkv, attn.qn.weight, attn.kn.weight, ang)
    return tuple(x.transpose(-2, -3) for x in heads)


def physical(x):
    return torch.cat((x[..., :M.N, :], x[..., M.N + M.G:, :]), -2)


def merge(attn, p, g):
    if STRICT_NUMERICS:
        # Keep the two original GEMM shapes and the two weight-gradient reductions.
        p = attn.out(p.transpose(-2, -3).flatten(-2))
        g = attn.out(g.transpose(-2, -3).flatten(-2))
        return torch.cat((p[:, :, :M.N], g, p[:, :, M.N:]), 2)
    all_rows = torch.cat((p[..., :M.N, :], g, p[..., M.N:, :]), -2)
    return attn.out(all_rows.transpose(-2, -3).flatten(-2))


def spatial(block, h, ang, phys):
    """Training-only spatial path with one shared output projection."""
    q, k, v = block.attn.project(h, ang)
    kp, vp = physical(k), physical(v)

    def attend(query, key, value):
        return F.scaled_dot_product_attention(
            query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1)
        ).unflatten(0, query.shape[:2])

    p = attend(physical(q), kp, vp)
    g = attend(q[..., M.N:M.N + M.G, :], k, v)
    return merge(block.attn, p, g), (kp, vp)


def pack(x, lag):
    """A frame may supply multiple queries' windows. Expose those windows as views."""
    padded = F.pad(x.transpose(1, 2), (0, 0, 0, 0, lag, 0))
    return padded.unfold(2, lag + 1, 1).movedim(-1, 3).flatten(3, 4)


def dense_time(block, h, ang, win=None, cache=None, phys=None, cur=None, ctx=None):
    if win is None or ctx is not None or cur is not None or phys is None:
        return NATIVE_TIME(block, h, ang, win, cache, phys, cur, ctx)
    idx, ok = win
    n, lag = h.shape[2], idx.shape[1] - 1
    q, k, v = block.attn.project(h, ang[:, :, None].expand(-1, -1, n, -1))
    b, _, heads, _, _ = q.shape
    kw, vw = (pack(x, lag).flatten(0, 1) for x in (k, v))
    allowed = ok[:, None, :, None].repeat_interleave(n, -1)
    token = torch.arange((lag + 1) * n, device=q.device)
    permitted = (token % n < M.N) | (token % n >= M.N + M.G)
    if block.past:
        permitted = permitted | (token < lag * n)

    def attend(query, mask):
        mask = mask.expand(-1, heads, -1, -1, -1).flatten(0, 1)
        out = F.scaled_dot_product_attention(query.flatten(0, 1), kw, vw, attn_mask=mask)
        return out.unflatten(0, (b, heads)).transpose(1, 2)

    qh = q.transpose(1, 2)
    p = attend(physical(qh), allowed & permitted)
    g = attend(qh[..., M.N:M.N + M.G, :], allowed)
    return merge(block.attn, p, g), (k, v)


def install(fused_qk=True, temporal=True, strict=False):
    """Install once before training. The optional Block.forward patch calls spatial directly.

    Strict mode preserves FP32 Q/K until SDPA, including gradient accumulation over
    repeated keys, and the original two output projections with their separate reductions.
    """
    global STRICT_NUMERICS
    STRICT_NUMERICS = strict
    M.Block.dense_time = dense_time if temporal else NATIVE_TIME
    M.Attention.project = project if fused_qk else NATIVE_PROJECT
