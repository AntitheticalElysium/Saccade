"""Fused CUDA kernels for AP1's training pass and look pass (AGENT.md decision 3 item 7): Liger-style operator fusion
and FlashAttention's memory-traffic principle, as Codex built and measured them (artifacts/experiments/
20261208_ap1_handoff_speed/pointwise.py, 20261208_ap1_speed_attention/fast.py strict mode, 20261208_ap1_speed_eye
rotary.py / modulate.py). Each keeps the native op's bf16 rounding sites and disables float contraction; the native
code in model.py and gaze_rollout.py is the reference (tests/test_fused.py) and the path CPUs and other shapes take.
Token layout: rows [0, n) physical cells, [n, n + g) glimpse, the rest physical."""
import torch
import triton
import triton.language as tl

ENABLED = True                                                          # False: the native reference everywhere (tests)


def bf16_autocast(x) -> bool:
    return (ENABLED and x.is_cuda and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16)


# ---- the training pass: per-group adaLN modulation and gated residuals, SwiGLU ----

@triton.jit
def _mix(X, A, B, Add, Y, NROWS, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr,
         D: tl.constexpr, STRIDE: tl.constexpr, RESIDUAL: tl.constexpr, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = at < NROWS
    token = (at // D) % T
    glimpse = (token >= N) & (token < N + G)
    index = (at // (T * D)) * STRIDE + at % D
    coeff = tl.where(glimpse, tl.load(B + index, valid, 0.), tl.load(A + index, valid, 0.)).to(tl.float32)
    x = tl.load(X + at, valid, 0.).to(tl.float32)
    if RESIDUAL:
        gated = (coeff * x).to(tl.bfloat16).to(tl.float32)
        y = tl.load(Add + at, valid, 0.).to(tl.float32) + gated
    else:
        scale = tl.where(glimpse, tl.load(B + index + D, valid, 0.), tl.load(A + index + D, valid, 0.)).to(tl.float32)
        y = x * (scale + 1.).to(tl.bfloat16).to(tl.float32) + coeff
    tl.store(Y + at, y, valid)


@triton.jit
def _split_grad(V, Row, Phys, Fine, DELTA: tl.constexpr, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr):
    top = tl.sum(tl.where(Row < N, V, 0.), 0).to(tl.bfloat16).to(tl.float32)
    tail = tl.sum(tl.where((Row >= N + G) & (Row < T), V, 0.), 0).to(tl.bfloat16).to(tl.float32)
    f = tl.sum(tl.where((Row >= N) & (Row < N + G), V, 0.), 0)
    tl.store(Phys + DELTA, top + tail)
    tl.store(Fine + DELTA, f)


@triton.jit
def _back(X, A, B, DY, DX, DA, DB, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr,
          D: tl.constexpr, STRIDE: tl.constexpr, RESIDUAL: tl.constexpr, COLS: tl.constexpr):
    fr = tl.program_id(0)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    row = tl.arange(0, 128)[:, None]
    valid = row < T
    off = (fr * T + row) * D + col[None, :]
    x = tl.load(X + off, valid, 0.).to(tl.float32)
    dy = tl.load(DY + off, valid, 0.).to(tl.float32)
    glimpse = (row >= N) & (row < N + G)
    start = fr * STRIDE + col
    if RESIDUAL:
        dy = dy.to(tl.bfloat16).to(tl.float32)
        a = tl.load(A + start).to(tl.float32)
        b = tl.load(B + start).to(tl.float32)
        weight = (x * dy).to(tl.bfloat16).to(tl.float32)
        _split_grad(weight, row, DA + fr * D + col, DB + fr * D + col, 0, N, G, T)
    else:
        a = (1. + tl.load(A + start + D).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        b = (1. + tl.load(B + start + D).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        _split_grad(dy, row, DA + fr * 2 * D + col, DB + fr * 2 * D + col, 0, N, G, T)
        _split_grad(x * dy, row, DA + fr * 2 * D + col, DB + fr * 2 * D + col, D, N, G, T)
    tl.store(DX + off, dy * tl.where(glimpse, b[None, :], a[None, :]), valid)


class Modulate(torch.autograd.Function):
    """x [B, T, n_tok, W]: x * (1 + scale) + shift from (shift, scale) views p / g [B, T, 2W] or, with `add`, the gated
    residual add + gate * x from gate views [B, T, W]; physical rows take p's coefficients, glimpse rows g's."""

    @staticmethod
    def forward(ctx, x, p, g, add, n, gl):
        x = x.contiguous()
        residual = add is not None
        ctx.save_for_backward(x, p, g)
        ctx.residual, ctx.n, ctx.gl = residual, n, gl
        t, d = x.shape[-2:]
        assert p.stride(-2) == g.stride(-2) and t <= 128 and d % 32 == 0
        out = torch.empty_like(x, dtype=add.dtype if residual else torch.bfloat16)
        _mix[(triton.cdiv(x.numel(), 1024),)](x, p, g, add, out, x.numel(), n, gl, t, d, p.stride(-2),
                                              residual, 1024, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, p, g = ctx.saved_tensors
        dx, dp, dg = torch.empty_like(x), p.new_empty(p.shape), g.new_empty(g.shape)
        t, d = x.shape[-2:]
        _back[(x.shape[0] * x.shape[1], d // 32)](x, p, g, grad.contiguous(), dx, dp, dg, ctx.n, ctx.gl, t, d,
                                                  p.stride(-2), ctx.residual, 32, num_warps=4, enable_fp_fusion=False)
        return dx, dp, dg, grad if ctx.residual else None, None, None


@triton.jit
def _swiglu(X, Y, Delta, DX, Count, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACK: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = ix < Count
    src = (ix // WIDTH) * 2 * WIDTH + ix % WIDTH
    a = tl.load(X + src, ok, 0.).to(tl.float32)
    b = tl.load(X + src + WIDTH, ok, 0.).to(tl.float32)
    sig = 1. / (1. + tl.exp(-a))
    silu = (a * sig).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dy = tl.load(Delta + ix, ok, 0.).to(tl.float32)
        da = (dy * b).to(tl.bfloat16).to(tl.float32)
        tl.store(DX + src, da * sig * (1. + a * (1. - sig)), ok)
        tl.store(DX + src + WIDTH, dy * silu, ok)
    else:
        tl.store(Y + ix, silu * b, ok)


class SwiGLU(torch.autograd.Function):
    """silu(a) * b of pair = [a, b] along the last dimension."""

    @staticmethod
    def forward(ctx, pair):
        ctx.save_for_backward(pair)
        width = pair.shape[-1] // 2
        y = pair.new_empty((*pair.shape[:-1], width))
        _swiglu[(triton.cdiv(y.numel(), 1024),)](pair, y, None, None, y.numel(), width, 1024, False)
        return y

    @staticmethod
    def backward(ctx, dy):
        pair, = ctx.saved_tensors
        dx = torch.empty_like(pair)
        _swiglu[(triton.cdiv(dy.numel(), 1024),)](pair, None, dy.contiguous(), dx, dy.numel(), dy.shape[-1], 1024, True)
        return dx


# ---- the training pass: QK RMSNorm and rotary in one kernel (fp32 through the rotation, as native) ----

@triton.jit
def _norm_rotary(X, WQ, WK, Cos, Sin, Q, K, rows, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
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
    """raw = qkv [..., n, 3, H, hd] (contiguous), angles [..., n, hd / 2] -> rotary(RMSNorm(q)), rotary(RMSNorm(k))
    in fp32 [..., n, H, hd], and v (a view of raw)."""
    ROWS = 32

    @staticmethod
    def forward(ctx, raw, q_weight, k_weight, angles):
        heads, width = raw.shape[-2:]
        rows = raw.numel() // (3 * width)
        shape = (*raw.shape[:-3], heads, width)
        q, k = raw.new_empty(shape, dtype=torch.float32), raw.new_empty(shape, dtype=torch.float32)
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        _norm_rotary[(triton.cdiv(rows, NormalizedRotary.ROWS), 2)](
            raw, q_weight, k_weight, cos, sin, q, k, rows, heads, width, NormalizedRotary.ROWS,
            num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(raw, q_weight, k_weight, cos, sin)
        return q, k, raw[..., 2, :, :]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        raw, q_weight, k_weight, cos, sin = ctx.saved_tensors
        heads, width = raw.shape[-2:]
        rows = raw.numel() // (3 * width)
        grid = (triton.cdiv(rows, NormalizedRotary.ROWS), 2)
        dx, dw = torch.empty_like(raw), q_weight.new_empty((*grid, width))
        _norm_rotary_backward[grid](raw, q_weight, k_weight, cos, sin, dq.contiguous(), dk.contiguous(), dv.contiguous(),
                                    dx, dw, rows, heads, width, NormalizedRotary.ROWS, num_warps=4, enable_fp_fusion=False)
        dqw, dkw = dw.sum(0).unbind()
        return dx, dqw, dkw, None


# ---- the look pass (detached, one frame per stream, inside its CUDA graph) ----

@triton.jit
def _rounded_bf16(v):
    # Round-to-nearest-even, the same on the Triton interpreter and the GPU.
    bits = v.to(tl.uint32, bitcast=True)
    rounded = bits + 0x7fff + ((bits >> 16) & 1)
    upper = tl.where(v == v, rounded >> 16, 0x7fc0)
    return upper.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _rotate(x, cs, sn, out, count, heads: tl.constexpr, rows: tl.constexpr, half_width: tl.constexpr,
            stride_b: tl.constexpr, stride_h: tl.constexpr, stride_row: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    pair = i % half_width
    row = (i // half_width) % rows
    h = (i // (rows * half_width)) % heads
    b = i // (heads * rows * half_width)
    source = b * stride_b + h * stride_h + row * stride_row + 2 * pair
    angle = row * half_width + pair
    a = tl.load(x + source, valid, other=0.).to(tl.float32)
    z = tl.load(x + source + 1, valid, other=0.).to(tl.float32)
    c = tl.load(cs + angle, valid, other=0.)
    s = tl.load(sn + angle, valid, other=0.)
    real, imag = a * c - z * s, a * s + z * c
    if out.dtype.element_ty == tl.bfloat16:
        real, imag = _rounded_bf16(real), _rounded_bf16(imag)
    tl.store(out + 2 * i, real, valid)
    tl.store(out + 2 * i + 1, imag, valid)


def eye_rotary_ok(x, cos, sin) -> bool:
    return (ENABLED and x.is_cuda and not torch.is_grad_enabled() and x.ndim == 5 and x.shape[1] == 1 and x.stride(-1) == 1
            and x.shape[-1] % 2 == 0 and cos.is_contiguous() and sin.is_contiguous()
            and cos.dtype == sin.dtype == torch.float32 and cos.shape == sin.shape == (1, 1, 1, x.shape[3], x.shape[4] // 2))


def eye_rotary(x, cos, sin):
    """x [B, 1, H, n, hd] rotated by per-row angles cos / sin [1, 1, 1, n, hd / 2], in x's dtype."""
    _, _, heads, rows, width = x.shape
    n = x.numel() // 2
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rotate[(triton.cdiv(n, 256),)](x, cos, sin, out, n, heads, rows, width // 2, x.stride(0), x.stride(2), x.stride(3),
                                    256, enable_fp_fusion=False)
    return out


@triton.jit
def _combine(x, m, y, out, n, rows: tl.constexpr, width: tl.constexpr, stride_m: tl.constexpr, stride_y: tl.constexpr,
             residual: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < n
    batch = i // (rows * width)
    col = i % width
    src = tl.load(x + i, valid, other=0.)
    mod = tl.load(m + batch * stride_m + col, valid, other=0.).to(tl.float32)
    if residual:
        update = tl.load(y + i, valid, other=0.).to(tl.float32)
        z = src + _rounded_bf16(mod * update).to(tl.float32)
    else:
        shift = tl.load(y + batch * stride_y + col, valid, other=0.).to(tl.float32)
        z = src * _rounded_bf16(mod + 1.).to(tl.float32) + shift
    tl.store(out + i, z, valid)


def eye_modulate(x, m, y, residual):
    """The look pass's adaLN: x + m * y (residual) or x * (1 + m) + y, x fp32 [B, 1, n, W], m / y bf16 rows [B, 1, 1, W]
    (y as x with residual); any other input takes the native expression."""
    if (not ENABLED or not x.is_cuda or torch.is_grad_enabled() or x.dtype != torch.float32 or m.dtype != torch.bfloat16
            or y.dtype != torch.bfloat16
            or x.ndim != 4 or x.shape[1] != 1 or not x.is_contiguous() or m.stride(-1) != 1
            or m.shape != (x.shape[0], 1, 1, x.shape[-1])
            or (residual and (not y.is_contiguous() or y.shape != x.shape))
            or (not residual and (y.stride(-1) != 1 or y.shape != m.shape))):
        return x + m * y if residual else x * (1 + m) + y
    n = x.numel()
    out = torch.empty_like(x)
    _combine[(triton.cdiv(n, 512),)](x, m, y, out, n, x.shape[-2], x.shape[-1], m.stride(0), y.stride(0), residual, 512,
                                     enable_fp_fusion=False)
    return out
