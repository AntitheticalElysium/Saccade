"""Fused CUDA kernels for AP1's training pass and look pass (AGENT.md decision 3 item 7): Liger-style operator fusion
and FlashAttention's memory-traffic principle, as Codex built and measured them (artifacts/experiments/
20261208_ap1_handoff_speed/pointwise.py, 20261208_ap1_speed_attention/fast.py strict mode, 20261208_ap1_speed_eye
modulate.py; 20261221_memory_runtime layers.py, optimize.py, fast.py). Each keeps the native op's bf16 rounding sites and
disables float contraction; the native code in model.py and gaze_rollout.py is the reference (tests/test_fused.py) and the
path CPUs and other shapes take. The memory's own kernels are in asking.py.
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
def _norm_mix(X, P, F, Y, Inv, Delta, Rows, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
              STRIDE: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, D)[None, :]
    ok = (r < Rows)[:, None]
    at = r[:, None] * D + col
    token = r % T
    glimpse = ((token >= N) & (token < N + G))[:, None]
    c = (r // T)[:, None] * STRIDE + col
    x = tl.load(X + at, ok, 0.).to(tl.float32)
    scale = tl.where(glimpse, tl.load(F + c + D, ok, 0.), tl.load(P + c + D, ok, 0.)).to(tl.float32)
    scale = (1. + scale).to(tl.bfloat16).to(tl.float32)
    if BACK:
        inv = tl.load(Inv + r, r < Rows, 0.)[:, None]
        z = x * inv
        d = tl.load(Delta + at, ok, 0.).to(tl.float32) * scale
        tl.store(Y + at, (d - z * tl.sum(d * z, 1)[:, None] / D) * inv, ok)
    else:
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + 1.1920928955078125e-7)
        shift = tl.where(glimpse, tl.load(F + c, ok, 0.), tl.load(P + c, ok, 0.)).to(tl.float32)
        tl.store(Inv + r, inv, r < Rows)
        tl.store(Y + at, x * inv[:, None] * scale + shift, ok)


@triton.jit
def _norm_mix_grad(X, Inv, Delta, DP, DF, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
                   COLS: tl.constexpr):
    frame = tl.program_id(0)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    row = tl.arange(0, 128)
    ok = (row < T)[:, None]
    at = (frame * T + row)[:, None] * D + col[None, :]
    d = tl.load(Delta + at, ok, 0.).to(tl.float32)
    z = tl.load(X + at, ok, 0.).to(tl.float32) * tl.load(Inv + frame * T + row, row < T, 0.)[:, None]
    out = frame * 2 * D + col
    _split_grad(d, row[:, None], DP + out, DF + out, 0, N, G, T)
    _split_grad(d * z, row[:, None], DP + out, DF + out, D, N, G, T)


class NormModulate(torch.autograd.Function):
    """RMSNorm(x) * (1 + scale) + shift in one kernel, x fp32 [B, T, n_tok, W] and the (shift, scale) views as
    Modulate's."""

    @staticmethod
    def forward(ctx, x, p, g, n, gl):
        t, d = x.shape[-2:]
        assert x.is_contiguous() and x.dtype == torch.float32 and p.stride(-2) == g.stride(-2) and t <= 128 and d % 32 == 0
        rows = x.numel() // d
        inv, out = x.new_empty(rows), torch.empty_like(x, dtype=torch.bfloat16)
        _norm_mix[(triton.cdiv(rows, 8),)](x, p, g, out, inv, None, rows, n, gl, t, d, p.stride(-2), False, 8,
                                           enable_fp_fusion=False)
        ctx.save_for_backward(x, p, g, inv)
        ctx.n, ctx.gl = n, gl
        return out

    @staticmethod
    def backward(ctx, grad):
        x, p, g, inv = ctx.saved_tensors
        t, d = x.shape[-2:]
        rows, grad = x.numel() // d, grad.contiguous()
        dx, dp, dg = torch.empty_like(x), p.new_empty(p.shape), g.new_empty(g.shape)
        _norm_mix[(triton.cdiv(rows, 8),)](x, p, g, dx, inv, grad, rows, ctx.n, ctx.gl, t, d, p.stride(-2), True, 8,
                                           enable_fp_fusion=False)
        _norm_mix_grad[(x.shape[0] * x.shape[1], d // 32)](x, inv, grad, dp, dg, ctx.n, ctx.gl, t, d, 32,
                                                           enable_fp_fusion=False)
        return dx, dp, dg, None, None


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


# ---- the memory's gated injection (PlaceMemory.inject) and the spatial record (Record.scan) ----

@triton.jit
def _inject(X, R, Gate, Slot, Y, Count, N: tl.constexpr, T: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
            BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = at < Count
    token = (at // D) % T
    slot = tl.load(Slot + token, ok & (token < N), -1)
    r = tl.load(R + ((at // (T * D)) * S + slot) * D + at % D, ok & (slot >= 0), 0.).to(tl.float32)
    tl.store(Y + at, tl.load(X + at, ok, 0.) + r * tl.load(Gate + at % D), ok)


@triton.jit
def _inject_grad(Delta, R, Gate, Slot, DR, DG, Rows, N: tl.constexpr, T: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                 BLOCK: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    slot = tl.load(Slot + row % N, row < Rows, -1)
    ok = (slot >= 0)[:, None]
    g = tl.load(Delta + (row // N * T + row % N)[:, None] * D + col[None, :], ok, 0.).to(tl.float32)
    at = (row // N * S + slot)[:, None] * D + col[None, :]
    r = tl.load(R + at, ok, 0.).to(tl.float32)
    tl.store(DR + at, g * tl.load(Gate + col)[None, :], ok)
    tl.store(DG + tl.program_id(0) * D + col, tl.sum(r * g, 0))


class Inject(torch.autograd.Function):
    """x + gate * r at the cells with a slot: x fp32 [B, T, n_tok, W], r bf16 [B, T, S, W], slot int32 [N] (-1: none)."""

    @staticmethod
    def forward(ctx, x, r, gate, slot):
        ctx.save_for_backward(r, gate, slot)
        ctx.t, d = x.shape[-2:]
        out = torch.empty_like(x)
        _inject[(triton.cdiv(x.numel(), 1024),)](x, r, gate, slot, out, x.numel(), len(slot), ctx.t, r.shape[-2], d, 1024,
                                                 enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        r, gate, slot = ctx.saved_tensors
        (b, t, s, d), n = r.shape, len(slot)
        blocks = triton.cdiv(b * t * n, 64)
        dr, dg = torch.empty_like(r), gate.new_empty((blocks, d))
        _inject_grad[(blocks, d // 32)](grad.contiguous(), r, gate, slot, dr, dg, b * t * n, n, ctx.t, s, d, 64, 32,
                                        enable_fp_fusion=False)
        return grad, dr, dg.sum(0), None


@triton.jit
def _record(X, A, B, First, State, Before, After, L, C: tl.constexpr, MODES: tl.constexpr, N: tl.constexpr,
            BLOCK: tl.constexpr):
    H: tl.constexpr = C * MODES                                          # a cell's features: H real, then H imaginary parts
    lane = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    at = i // H * 2 * H + i % H
    mode = i % MODES * 2
    ar, ai, br, bi = tl.load(A + mode), tl.load(A + mode + 1), tl.load(B + mode), tl.load(B + mode + 1)
    re = tl.load(State + lane * N * 2 * H + at)
    im = tl.load(State + lane * N * 2 * H + at + H)
    for t in range(0, L):
        step = lane * L + t
        reset = tl.load(First + step)
        re, im = tl.where(reset, 0., re), tl.where(reset, 0., im)
        x = tl.load(X + step * N * C + i // MODES).to(tl.float32)
        pos = step * N * 2 * H + at
        tl.store(Before + pos, re)
        tl.store(Before + pos + H, im)
        old = re
        re = (ar * re - ai * im) + br * x
        im = (ar * im + ai * old) + bi * x
        tl.store(After + pos, re)
        tl.store(After + pos + H, im)


def record(x, first, state, a, b):
    """Record.scan's recurrence: x [B, L, N, C], first [B, L], state fp32 [B, N, 2 C modes], a / b complex [modes]."""
    B, L, n, c = x.shape
    before = torch.empty((B, L, *state.shape[1:]), device=x.device)
    after = torch.empty_like(before)
    block = c * len(a) // 4
    _record[(B, n * 4)](x.contiguous(), torch.view_as_real(a), torch.view_as_real(b), first.contiguous(), state.contiguous(),
                        before, after, L, c, len(a), n, block, enable_fp_fusion=False)
    return before, after


# ---- the training pass: attention over the coarse tokens and over the glimpse's, each with its own mask (Codex, 20261226_query_speed/spatial.py, temporal.py) ----

@triton.jit
def _split(Q, K, V, Qp, Kp, Vp, Qg, Kg, Vg, Count, VS: tl.constexpr, T: tl.constexpr, N: tl.constexpr, G: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    """Tokens in memory order, C numbers each (every head's): rounded once, and written where the two searches read them."""
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, c, ok = at // C, at % C, at < Count
    frame, cell = token // T, token % T
    fine = (cell >= N) & (cell < N + G)
    p, g = (frame * (T - G) + tl.where(cell < N, cell, cell - G)) * C + c, (frame * G + cell - N) * C + c
    q, k, v = tl.load(Q + at, ok, 0.).to(tl.bfloat16), tl.load(K + at, ok, 0.).to(tl.bfloat16), tl.load(V + token * VS + c, ok, 0.)
    tl.store(Qp + p, q, ok & ~fine), tl.store(Kp + p, k, ok & ~fine), tl.store(Vp + p, v, ok & ~fine)
    tl.store(Qg + g, q, ok & fine), tl.store(Kg + at, k, ok), tl.store(Vg + at, v, ok)


@triton.jit
def _at(Z, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, frame, h, j, x, ok):
    return tl.load(Z + frame * S0 + h * S1 + j * S2 + x, ok, 0.).to(tl.float32)


@triton.jit
def _joined(DQp, DKp, DVp, DQg, DKg, DVg, DQ, DK, DV, Count, T: tl.constexpr, N: tl.constexpr, G: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
            P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, h, x, ok = at // (H * D), at // D % H, at % D, at < Count
    f, j = token // T, token % T
    fine, p = (j >= N) & (j < N + G), tl.where(j < N, j, j - G)
    tl.store(DQ + at, tl.where(fine, _at(DQg, S0, S1, S2, f, h, j - N, x, ok & fine), _at(DQp, P0, P1, P2, f, h, p, x, ok & ~fine)), ok)
    tl.store(DK + at, _at(DKg, K0, K1, K2, f, h, j, x, ok) + _at(DKp, P0, P1, P2, f, h, p, x, ok & ~fine), ok)
    tl.store(DV + at, _at(DVg, K0, K1, K2, f, h, j, x, ok) + _at(DVp, P0, P1, P2, f, h, p, x, ok & ~fine), ok)


class Split(torch.autograd.Function):
    """One frame's attention, q, k, v [B, T, H, n, d] as NormalizedRotary leaves them -> in bf16, (q, k, v) of the coarse tokens among themselves, and q of the n0 .. n0 + g
    glimpse tokens with every token's k and v. The gradients of the two searches are added in full precision, in one write."""

    @staticmethod
    def forward(ctx, q, k, v, n0, g):
        B, T, H, n, d = q.shape
        assert q.transpose(-2, -3).is_contiguous() and k.transpose(-2, -3).is_contiguous() and v.dtype == torch.bfloat16
        assert v.stride(-1) == 1 and v.stride(-3) == d and v.stride(1) == n * v.stride(-2) and v.stride(0) == T * v.stride(1)
        ctx.like, ctx.shape = (q.dtype, k.dtype, v.dtype), (B, T, H, n, d, n0, g)
        parts = [torch.empty((B, T, m, H, d), device=q.device, dtype=v.dtype) for m in (n - g, n - g, n - g, g, n, n)]
        _split[(triton.cdiv(q.numel(), 1024),)](q, k, v, *parts, q.numel(), v.stride(-2), n, n0, g, H * d, 1024, num_warps=4)
        return tuple(x.transpose(2, 3) for x in parts)

    @staticmethod
    def backward(ctx, *grads):
        B, T, H, n, d, n0, g = ctx.shape
        grads = [z if z.stride(-1) == 1 and z.stride(0) == z.stride(1) * T else z.contiguous() for z in grads]
        if not grads[0].stride() == grads[1].stride() == grads[2].stride() or grads[4].stride() != grads[5].stride():
            grads = [z.contiguous() for z in grads]
        out = [torch.empty((B, T, n, H, d), device=grads[0].device, dtype=t) for t in ctx.like]
        size, strides = out[0].numel(), (z.stride()[1:4] for z in (grads[0], grads[3], grads[4]))
        _joined[(triton.cdiv(size, 1024),)](*grads, *out, size, n, n0, g, H, d, 1024, *(s for z in strides for s in z), num_warps=4)
        return (*(z.transpose(2, 3) for z in out), None, None)


@triton.jit
def _fold(G1, G2, Z, T, U0: tl.constexpr, U1: tl.constexpr, U2: tl.constexpr, N: tl.constexpr, H: tl.constexpr, A: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    """A frame's keys were read by itself and by the A - 1 frames after it, in two searches: what each asks of them, added up."""
    at, lane, x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK), tl.program_id(1), tl.arange(0, D)
    frame, h, j = at // (H * N), at // N % H, at % N
    d = tl.full((BLOCK, D), 0., tl.float32)
    for lag in tl.static_range(0, A):
        off, ok = ((lane * H + h) * U0 + (frame + lag) * U1 + ((A - 1 - lag) * N + j) * U2)[:, None] + x[None, :], (frame + lag < T)[:, None]
        d += tl.load(G1 + off, ok, 0.).to(tl.float32) + tl.load(G2 + off, ok, 0.).to(tl.float32)
    tl.store(Z + (at + lane * T * H * N)[:, None] * D + x[None, :], d, (frame < T)[:, None])


class Windows(torch.autograd.Function):
    """The keys k [B, T, H, n, d], in full precision, as the frames of a temporal window read them -> twice the same bf16 view [B H, T, (w + 1) n, d], slot w the frame itself: one
    for the search of the coarse tokens, one for the glimpse's, so that their gradients are added in full precision."""

    @staticmethod
    def forward(ctx, k, w):
        ctx.shape = (*k.shape, w + 1)
        y = torch.nn.functional.pad(k.to(torch.bfloat16).transpose(1, 2), (0, 0, 0, 0, w, 0)).unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4).flatten(0, 1)
        return y, y.view_as(y)

    @staticmethod
    def backward(ctx, a, b):
        B, T, H, n, d, w = ctx.shape
        if a.stride() != b.stride() or a.stride(-1) != 1:
            a, b = a.contiguous(), b.contiguous()
        out = torch.empty((B, T, H, n, d), device=a.device)
        _fold[(triton.cdiv(T * H * n, 8), B)](a, b, out, T, *a.stride()[:3], n, H, w, d, 8, num_warps=4, enable_fp_fusion=False)
        return out, None


# ---- the look pass (detached, one frame per stream, inside its CUDA graph) ----

@triton.jit
def _rounded_bf16(v):
    # Round-to-nearest-even, the same on the Triton interpreter and the GPU.
    bits = v.to(tl.uint32, bitcast=True)
    rounded = bits + 0x7fff + ((bits >> 16) & 1)
    upper = tl.where(v == v, rounded >> 16, 0x7fc0)
    return upper.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _eye_norm(X, M, Shift, Y, Rows, T: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, D)[None, :]
    ok = (r < Rows)[:, None]
    x = tl.load(X + r[:, None] * D + col, ok, 0.).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, 1)[:, None] / D + 1.1920928955078125e-7)
    at = (r // T)[:, None] * STRIDE + col
    m = tl.load(M + at, ok, 0.).to(tl.float32)
    tl.store(Y + r[:, None] * D + col, x * (1. + m).to(tl.bfloat16).to(tl.float32) + tl.load(Shift + at, ok, 0.).to(tl.float32), ok)


def eye_ok(x) -> bool:
    return bf16_autocast(x) and not torch.is_grad_enabled() and x.dtype == torch.float32 and x.is_contiguous()


def eye_norm(x, m, shift):
    """RMSNorm(x) * (1 + m) + shift, x fp32 [B, 1, n, W], m / shift bf16 [B, 1, 1, W]: the bf16 the next linear reads."""
    t, d = x.shape[-2:]
    out, rows = torch.empty_like(x, dtype=torch.bfloat16), x.numel() // d
    _eye_norm[(triton.cdiv(rows, 8),)](x, m, shift, out, rows, t, d, m.stride(0), 8, enable_fp_fusion=False)
    return out


def eye_heads(raw, q_weight, k_weight, cos, sin):
    """NormalizedRotary's q and k for the look pass: raw = qkv [B, 1, n, 3, H, hd], angles [B, n, hd / 2] contiguous."""
    heads, width = raw.shape[-2:]
    q = raw.new_empty((*raw.shape[:-3], heads, width))
    k = torch.empty_like(q)
    rows = q.numel() // width
    _norm_rotary[(triton.cdiv(rows, 32), 2)](raw, q_weight, k_weight, cos, sin, q, k, rows, heads, width, 32,
                                             enable_fp_fusion=False)
    return q, k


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
