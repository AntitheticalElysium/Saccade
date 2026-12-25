"""Writing memories out for each asking frame, and asking them, in fused kernels (Triton). The same in plain PyTorch is in test_recall.py, which compares the
two, gradients included.

    a memory, for a frame:   e = LayerNorm(content + W2 gelu(W1 waves(place from here, distance, age)));   per head, key = e WK, value = e WV
    a question's score:      q . (key, look, situation);   the empty answer has a score of its own, and nothing to say
    what it is told:         the values' average under the softmax of the scores

Nothing is kept that can be made again. The scores never leave the kernel: the way back makes them again from one number per question, the softmax's log
normaliser (FlashAttention, arXiv 2205.14135, 2307.08691). All the rounds share one way back over the memories: each leaves its questions and their
gradients on a tape, and autograd runs `Write.backward` once every round has gone back. A memory's content is one row of `table`, however many frames ask
for it. Keys, values and questions are fp16, gradients bf16 (for its range), sums fp32.
"""
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl
from torch.nn.functional import pad

D, A, C, X, S = 32, 32, 128, 64, 81                                      # a head's key and value; look and situation; an experience; its place's waves (41, padded); cells
WAVES, ROW = 6, C + A                                                    # a row of the table: content, then look and situation
SIT = A // 2                                                             # the situation is the second half of A


@triton.jit
def _place(at, Point, Pose, Now, Period, f, WAVES: tl.constexpr, X: tl.constexpr, S: tl.constexpr):
    """The memories `at` [E] from frame f: sines and cosines of (ahead, left, up), those / 10, log distance then, log age [E, X]."""
    m = Pose + f * 12                                                    # the body's three axes, then where it is
    x, y, z = tl.load(Point + at * 4) - tl.load(m + 9), tl.load(Point + at * 4 + 1) - tl.load(m + 10), tl.load(Point + at * 4 + 2) - tl.load(m + 11)
    ahead = x * tl.load(m) + y * tl.load(m + 1) + z * tl.load(m + 2)
    left = x * tl.load(m + 3) + y * tl.load(m + 4) + z * tl.load(m + 5)
    up = x * tl.load(m + 6) + y * tl.load(m + 7) + z * tl.load(m + 8)
    far = tl.log(tl.maximum(tl.load(Point + at * 4 + 3), 0.05))
    age = tl.log(tl.maximum(tl.load(Now + f) - at // S, 0).to(tl.float32) + 1.)
    c = tl.arange(0, X)
    axis = tl.where(c < 6 * WAVES, (c % (3 * WAVES)) // WAVES, c - 6 * WAVES)[None, :]
    here = tl.where(axis == 0, ahead[:, None], tl.where(axis == 1, left[:, None], up[:, None]))
    angle = here * tl.load(Period + c % WAVES)[None, :]
    c = c[None, :]
    w = tl.where(c < 3 * WAVES, tl.sin(angle), tl.where(c < 6 * WAVES, tl.cos(angle), here * 0.1))
    return tl.where(c < 6 * WAVES + 3, w, tl.where(c == 6 * WAVES + 3, far[:, None], tl.where(c == 6 * WAVES + 4, age[:, None], 0.)))


@triton.jit
def _matrix(P, N: tl.constexpr, M: tl.constexpr):
    return tl.load(P + tl.arange(0, N)[:, None] * M + tl.arange(0, M)[None, :])


@triton.jit
def _write(Idx, Table, Point, Pose, Now, Period, W1, B1, W2, B2, Sum, Inv, n, C: tl.constexpr, X: tl.constexpr, S: tl.constexpr, ROW: tl.constexpr, WAVES: tl.constexpr,
           E: tl.constexpr, TILES: tl.constexpr):
    """A frame's memories: the sum of their parts, normalised [n, C], and the inverse of its spread."""
    f, c = tl.program_id(0), tl.arange(0, C)
    w1, w2, b1, b2 = _matrix(W1, X, C), _matrix(W2, C, C), tl.load(B1 + c), tl.load(B2 + c)
    for tile in range(0, TILES):
        r = (tl.program_id(1) * TILES + tile) * E + tl.arange(0, E)
        ok = r < n
        at = tl.maximum(tl.load(Idx + f * n + r, ok, other=0), 0)
        h = tl.dot(_place(at, Point, Pose, Now, Period, f, WAVES, X, S).to(tl.float16), w1) + b1[None, :]
        h = 0.5 * h * (1. + tl.erf(h * 0.7071067811865476))
        s = tl.dot(h.to(tl.float16), w2) + b2[None, :] + tl.load(Table + at[:, None] * ROW + c[None, :]).to(tl.float32)
        s -= tl.sum(s, 1)[:, None] / C
        inv = tl.rsqrt(tl.sum(s * s, 1) / C + 1e-5)
        tl.store(Sum + (f * n + r[:, None]) * C + c[None, :], (s * inv[:, None]).to(tl.float16), ok[:, None])
        tl.store(Inv + f * n + r, inv, ok)


@triton.jit
def _heads(Sum, WK, WV, BK, BV, K, V, n, C: tl.constexpr, E: tl.constexpr, TILES: tl.constexpr):
    """Every head's keys and values, side by side, from the normalised sums."""
    c = tl.arange(0, C)
    wk, wv, bk, bv = _matrix(WK, C, C), _matrix(WV, C, C), tl.load(BK + c), tl.load(BV + c)
    for tile in range(0, TILES):
        r = (tl.program_id(0) * TILES + tile) * E + tl.arange(0, E)
        ok, to = (r < n)[:, None], r[:, None] * C + c[None, :]
        s = tl.load(Sum + to, ok, other=0.)
        tl.store(K + to, (tl.dot(s, wk) + bk[None, :]).to(tl.float16), ok)
        tl.store(V + to, (tl.dot(s, wv) + bv[None, :]).to(tl.float16), ok)


@triton.jit
def _ask(Q, Empty, K, V, Table, Idx, Out, Norm, Go, DQ, DEmpty, n, PARTS: tl.constexpr, BACK: tl.constexpr, M: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
         A: tl.constexpr, C: tl.constexpr, ROW: tl.constexpr, E: tl.constexpr):
    """One frame's questions [H heads, M] over a part of its memories. BACK: from the gradient of what they were told, that of the questions."""
    f, part = tl.program_id(0), tl.program_id(1)
    h, m, d, a = tl.arange(0, H), tl.arange(0, M), tl.arange(0, D)[None, None, :], tl.arange(0, A)[None, None, :]
    g = (f * H + h[:, None]) * M + m[None, :]                            # a question; its part's own answer is kept apart
    to = (g * PARTS + part)
    qk, qa, empty = tl.load(Q + g[:, :, None] * (D + A) + d), tl.load(Q + g[:, :, None] * (D + A) + D + a), tl.load(Empty + g)
    acc = tl.full((H, M, D), 0., tl.float32)
    if BACK:
        norm, go = tl.load(Norm + g), tl.load(Go + g[:, :, None] * D + d)
        total = tl.sum(go * tl.load(Out + g[:, :, None] * D + d), 2)
        go = go.to(tl.bfloat16)
        also = tl.full((H, M, A), 0., tl.float32)
    else:
        top, mass = tl.where(part == 0, empty, -float("inf")), tl.full((H, M), 1., tl.float32)
    first = part * tl.cdiv(tl.cdiv(n, E), PARTS) * E
    for start in range(first, tl.minimum(n, first + tl.cdiv(tl.cdiv(n, E), PARTS) * E), E):
        r = start + tl.arange(0, E)
        at = tl.load(Idx + f * n + r, r < n, other=-1)
        ok, own = (at >= 0)[None, :, None], ((f * n + r[None, :, None]) * H + h[:, None, None]) * D + d
        k, v = tl.load(K + own, ok, other=0.), tl.load(V + own, ok, other=0.)
        t = tl.broadcast_to(tl.load(Table + at[None, :, None] * ROW + C + a, ok, other=0.), (H, E, A))
        z = tl.dot(qk, tl.permute(k, (0, 2, 1))) + tl.dot(qa, tl.permute(t, (0, 2, 1)))
        z = tl.where((at >= 0)[None, None, :], z, -float("inf"))
        if BACK:
            p = tl.exp(z - norm[:, :, None])
            p = (p * (tl.dot(go, tl.permute(v.to(tl.float32).to(tl.bfloat16), (0, 2, 1))) - total[:, :, None])).to(tl.bfloat16)
            acc += tl.dot(p, k.to(tl.float32).to(tl.bfloat16))
            also += tl.dot(p, t.to(tl.float32).to(tl.bfloat16))
        else:
            peak = tl.maximum(tl.maximum(top, tl.max(z, 2)), -1e30)      # (a part may hold nothing at all)
            fall = tl.exp(top - peak)
            p = tl.exp(z - peak[:, :, None])
            mass, top = mass * fall + tl.sum(p, 2), peak
            acc = acc * fall[:, :, None] + tl.dot(p.to(tl.float16), v)
    if BACK:
        tl.store(DQ + to[:, :, None] * (D + A) + d, acc)
        tl.store(DQ + to[:, :, None] * (D + A) + D + a, also)
        tl.store(DEmpty + to, tl.where(part == 0, -tl.exp(empty - norm) * total, 0.))
    else:
        tl.store(Out + to[:, :, None] * D + d, acc / tl.maximum(mass, 1e-30)[:, :, None])
        tl.store(Norm + to, top + tl.log(mass))


@triton.jit
def _owed(Q, Norm, Total, Go, K, V, Table, Idx, DK, DV, DS, n, M: tl.constexpr, H: tl.constexpr, D: tl.constexpr, A: tl.constexpr, SIT: tl.constexpr,
          C: tl.constexpr, ROW: tl.constexpr, E: tl.constexpr):
    """What all the rounds' questions of one head and frame owe each memory: the gradient of its key, value and situation."""
    f, h = tl.program_id(0), tl.program_id(1)
    g, m, d, a, u = f * H + h, tl.arange(0, M), tl.arange(0, D)[None, :], tl.arange(0, A)[None, :], tl.arange(0, SIT)[None, :]
    row = Q + (g * M + m[:, None]) * (D + A)
    qk, qa, qs = tl.load(row + d), tl.load(row + D + a), tl.load(row + D + A - SIT + u).to(tl.float32).to(tl.bfloat16)
    norm, total, go = tl.load(Norm + g * M + m), tl.load(Total + g * M + m), tl.load(Go + (g * M + m[:, None]) * D + d).to(tl.bfloat16)
    for start in range(0, n, E):
        r = start + tl.arange(0, E)
        at = tl.load(Idx + f * n + r, r < n, other=-1)
        ok, own, real = (at >= 0)[:, None], (f * n + r[:, None]) * H + h, (r < n)[:, None]
        k, v = tl.load(K + own * D + d, ok, other=0.), tl.load(V + own * D + d, ok, other=0.)
        t = tl.load(Table + at[:, None] * ROW + C + a, ok, other=0.)
        z = tl.dot(k, tl.trans(qk)) + tl.dot(t, tl.trans(qa))            # [E, M]
        p = tl.where(ok, tl.exp(z - norm[None, :]), 0.)
        s = (p * (tl.dot(v.to(tl.float32).to(tl.bfloat16), tl.trans(go)) - total[None, :])).to(tl.bfloat16)
        tl.store(DK + own * D + d, tl.dot(s, qk.to(tl.float32).to(tl.bfloat16)).to(tl.bfloat16), real)
        tl.store(DV + own * D + d, tl.dot(p.to(tl.bfloat16), go).to(tl.bfloat16), real)
        tl.store(DS + own * SIT + u, tl.dot(s, qs).to(tl.bfloat16), real)


@triton.jit
def _unheads(DK, DV, WK, WV, Delta, n, C: tl.constexpr, E: tl.constexpr, TILES: tl.constexpr):
    """_heads backwards: from the gradient of keys and values to that of the sums."""
    c = tl.arange(0, C)
    wk, wv = _matrix(WK, C, C), _matrix(WV, C, C)
    for tile in range(0, TILES):
        r = (tl.program_id(0) * TILES + tile) * E + tl.arange(0, E)
        ok, to = (r < n)[:, None], r[:, None] * C + c[None, :]
        tl.store(Delta + to, (tl.dot(tl.load(DK + to, ok, other=0.), wk) + tl.dot(tl.load(DV + to, ok, other=0.), wv)).to(tl.bfloat16), ok)


@triton.jit
def _shares(Sum, Delta, Out, Shift, n, C: tl.constexpr, E: tl.constexpr, TILES: tl.constexpr):
    """One program's share of a matrix's gradient, sums x keys' (or values'), and of its shift's."""
    i, c = tl.program_id(0), tl.arange(0, C)
    out, shift = tl.full((C, C), 0., tl.float32), tl.full((C,), 0., tl.float32)
    for tile in range(0, TILES):
        r = (i * TILES + tile) * E + tl.arange(0, E)
        ok, to = (r < n)[:, None], r[:, None] * C + c[None, :]
        d = tl.load(Delta + to, ok, other=0.)
        out += tl.dot(tl.trans(tl.load(Sum + to, ok, other=0.).to(tl.float32).to(tl.bfloat16)), d)
        shift += tl.sum(d.to(tl.float32), 0)
    tl.store(Out + (i * C + c[:, None]) * C + c[None, :], out)
    tl.store(Shift + i * C + c, shift)


@triton.jit
def _unwrite(Idx, Table, Point, Pose, Now, Period, W1, B1, W2, Sum, Inv, Delta, DS, DT, DW1, DB1, DW2, DB2, n, H: tl.constexpr, SIT: tl.constexpr, C: tl.constexpr,
             X: tl.constexpr, S: tl.constexpr, ROW: tl.constexpr, WAVES: tl.constexpr, E: tl.constexpr, PARTS: tl.constexpr):
    """_write backwards, for a part of one frame's memories: from the gradient of the normalised sums (Delta) to that of the contents and of the place's layers."""
    f, part, c, u = tl.program_id(0), tl.program_id(1), tl.arange(0, C), tl.arange(0, SIT)
    w1, back, b1 = _matrix(W1, X, C), tl.trans(_matrix(W2, C, C).to(tl.float32).to(tl.bfloat16)), tl.load(B1 + c)
    dw1, dw2 = tl.full((X, C), 0., tl.float32), tl.full((C, C), 0., tl.float32)
    db1, db2 = tl.full((C,), 0., tl.float32), tl.full((C,), 0., tl.float32)
    for start in range(part * E, n, E * PARTS):
        r = start + tl.arange(0, E)
        ok = r < n
        at = tl.maximum(tl.load(Idx + f * n + r, ok, other=0), 0)
        own = (f * n + r[:, None]) * C + c[None, :]
        d, s = tl.load(Delta + own, ok[:, None], other=0.).to(tl.float32), tl.load(Sum + own, ok[:, None], other=0.).to(tl.float32)
        d = (d - tl.sum(d, 1)[:, None] / C - s * (tl.sum(d * s, 1)[:, None] / C)) * tl.load(Inv + f * n + r, ok, other=0.)[:, None]
        db2 += tl.sum(d, 0)
        d = d.to(tl.bfloat16)
        to = DT + (f * n + r[:, None]) * (C + SIT)
        tl.store(to + c[None, :], d, ok[:, None])
        sit = tl.full((E, SIT), 0., tl.float32)
        for q in tl.static_range(H):
            sit += tl.load(DS + ((f * n + r[:, None]) * H + q) * SIT + u[None, :], ok[:, None], other=0.).to(tl.float32)
        tl.store(to + C + u[None, :], sit.to(tl.bfloat16), ok[:, None])
        x = _place(at, Point, Pose, Now, Period, f, WAVES, X, S)
        z = tl.dot(x.to(tl.float16), w1) + b1[None, :]
        rise = 0.5 * (1. + tl.erf(z * 0.7071067811865476))
        dw2 += tl.dot(tl.trans((z * rise).to(tl.bfloat16)), d)
        d = tl.dot(d, back) * (rise + z * tl.exp(-0.5 * z * z) * 0.3989422804014327)
        db1 += tl.sum(d, 0)
        dw1 += tl.dot(tl.trans(x.to(tl.bfloat16)), d.to(tl.bfloat16))
    g = f * PARTS + part
    tl.store(DW1 + (g * X + tl.arange(0, X)[:, None]) * C + c[None, :], dw1)
    tl.store(DW2 + (g * C + c[:, None]) * C + c[None, :], dw2)
    tl.store(DB1 + g * C + c, db1)
    tl.store(DB2 + g * C + c, db2)


@triton.jit
def _gather(DT, Order, Start, Out, W: tl.constexpr, W2: tl.constexpr, E: tl.constexpr):
    """One memory's gradient: the sum of those of the draws it was in."""
    k, c = tl.program_id(0), tl.arange(0, W2)
    a, b = tl.load(Start + k), tl.load(Start + k + 1)
    acc = tl.full((W2,), 0., tl.float32)
    for s in range(a, b, E):
        r = s + tl.arange(0, E)
        at = tl.load(Order + r, r < b, other=0)
        acc += tl.sum(tl.load(DT + at[:, None] * W + c[None, :], (r < b)[:, None] & (c < W)[None, :], other=0.).to(tl.float32), 0)
    tl.store(Out + k * W + c, acc, c < W)


@dataclass
class Memories:
    """n memories offered to each of F asking frames. idx [F, n]: a memory's row of the table, 81 to a stored frame; -1 shuts it out. geometry: each row's point
    and how far away it was [rows, 4]; the frames' axes and place [F, 12] and own stored frame [F], from which ages are counted; 2 pi / the waves' periods."""
    idx: torch.Tensor
    geometry: tuple
    table: torch.Tensor = None                                           # (these are left by Write)
    n: int = 0
    key: torch.Tensor = None
    value: torch.Tensor = None
    sums: torch.Tensor = None                                            # (for the way back)
    tape: list = field(default_factory=list)


def _run(kernel, grid, *args, warps=4, stages=2, **sizes):
    kernel[grid](*args, num_warps=warps, num_stages=stages, enable_fp_fusion=False, **sizes)


class Write(torch.autograd.Function):
    """-> a token that ties the rounds of questions (Ask) to this function's way back; the keys and values are left in `mem`."""

    @staticmethod
    def forward(ctx, mem, table, w1, b1, w2, b2, gain, shift, wk, wv):
        (F, n), dev, half = mem.idx.shape, table.device, torch.float16
        mem.table = table.to(half).contiguous()                          # (it comes in fp32: autograd gives a gradient its input's type, and fp16 would lose small ones)
        mem.n, mem.sums, inv = n, torch.empty(F, n, C, device=dev, dtype=half), torch.empty(F, n, device=dev)
        flat = [pad(w1.T, (0, 0, 0, X - w1.shape[1])).to(half).contiguous(), b1, w2.T.to(half).contiguous()]
        _run(_write, (F, triton.cdiv(n, 64 * 8)), mem.idx, mem.table, *mem.geometry, *flat, b2, mem.sums, inv, n, warps=8, stages=1, C=C, X=X, S=S, ROW=ROW, WAVES=WAVES, E=64, TILES=8)
        wide = [(w * gain).T.contiguous() for w in (wk, wv)]             # the norm's gain and shift, taken into the two matrices
        mem.key, mem.value = (torch.empty(F, n, len(wk), device=dev, dtype=half) for _ in range(2))
        _run(_heads, (triton.cdiv(F * n, 64 * 32),), mem.sums, *(w.to(half) for w in wide), wk @ shift, wv @ shift, mem.key, mem.value, F * n, C=C, E=64, TILES=32)
        ctx.mem, ctx.flat, ctx.inv, ctx.wide, ctx.heads, ctx.width = mem, flat, inv, wide, len(wk) // D, w1.shape[1]
        ctx.save_for_backward(gain, shift, wk, wv)
        if not any(ctx.needs_input_grad):
            mem.sums = None
        return torch.zeros((), device=dev)

    @staticmethod
    def backward(ctx, _):
        mem, H, (F, n), dev, (gain, shift, wk, wv) = ctx.mem, ctx.heads, ctx.mem.idx.shape, ctx.mem.idx.device, ctx.saved_tensors
        new, bf = lambda *s: torch.empty(s, device=dev), dict(device=dev, dtype=torch.bfloat16)
        q, norm, total, go = (torch.cat(z, 2).contiguous() for z in zip(*mem.tape))                       # every round's questions side by side
        M = 1 << (q.shape[2] - 1).bit_length()
        q, go = (pad(z, (0, 0, 0, M - z.shape[2])) for z in (q, go))
        norm, total = pad(norm, (0, M - norm.shape[2]), value=float("inf")), pad(total, (0, M - total.shape[2]))
        dk, dv, ds = (torch.empty(F, n, w, **bf) for w in (H * D, H * D, H * SIT))
        _run(_owed, (F, H), q, norm, total, go, mem.key, mem.value, mem.table, mem.idx, dk, dv, ds, n, M=M, H=H, D=D, A=A, SIT=SIT, C=C, ROW=ROW, E=64)
        mem.tape, mem.key, mem.value = [], None, None                    # (each is let go as soon as it has served: 6 GB card)
        shares = triton.cdiv(F * n, 32 * 64)
        ak, av, bk, bv = (new(shares, *s) for s in ((C, C), (C, C), (C,), (C,)))
        for d, whole, shift_ in ((dk, ak, bk), (dv, av, bv)):
            _run(_shares, (shares,), mem.sums, d, whole, shift_, F * n, stages=1, C=C, E=64, TILES=32)
        delta = torch.empty(F, n, C, **bf)
        _run(_unheads, (shares,), dk, dv, *(w.T.bfloat16().contiguous() for w in ctx.wide), delta, F * n, stages=1, C=C, E=32, TILES=64)
        del dk, dv, d
        parts, each = 4, torch.empty(F, n, C + SIT, **bf)
        dw1, db1, dw2, db2 = grads = [new(F * parts, *s) for s in ((X, C), (C,), (C, C), (C,))]
        _run(_unwrite, (F, parts), mem.idx, mem.table, *mem.geometry, *ctx.flat, mem.sums, ctx.inv, delta, ds, each, *grads, n, warps=8, stages=1, H=H, SIT=SIT, C=C, X=X, S=S, ROW=ROW,
             WAVES=WAVES, E=64, PARTS=parts)
        mem.sums = delta = ds = None
        at, order = mem.idx.flatten().sort()
        start, out = torch.searchsorted(at, torch.arange(len(mem.table) + 1, device=dev, dtype=at.dtype)).int(), new(len(mem.table), C + SIT)
        _run(_gather, (len(out),), each, order.int(), start, out, warps=1, W=C + SIT, W2=256, E=4)
        table = torch.cat([out[:, :C], out.new_zeros(len(out), A - SIT), out[:, C:]], 1)
        ak, av, bk, bv = ak.sum(0).T, av.sum(0).T, bk.sum(0), bv.sum(0)    # sums x gradient of the keys, as a linear layer holds it
        return (None, table, dw1.sum(0)[:ctx.width].T, db1.sum(0), dw2.sum(0).T, db2.sum(0), (ak * wk + av * wv).sum(0), bk @ wk + bv @ wv,
                ak * gain + bk[:, None] * shift, av * gain + bv[:, None] * shift)


class Ask(torch.autograd.Function):
    """q [F, heads, M, D + A]: each question beside the memories' keys, looks and situations, already scaled; empty [F, heads, M]: the empty answer's scores.
    -> what each is told [F, heads, M, D]."""

    @staticmethod
    def forward(ctx, token, mem, q, empty):
        (F, H, M, _), half, empty = q.shape, q.to(torch.float16).contiguous(), empty.float().contiguous()
        assert M >= 16 and M & (M - 1) == 0
        parts = max(1, 256 // F)                                         # (few frames, each with a long past: several programs share one)
        out, norm = torch.empty(F, H, M, parts, D, device=q.device), torch.empty(F, H, M, parts, device=q.device)
        ctx.mem, ctx.sizes = mem, dict(PARTS=parts, M=M, H=H, D=D, A=A, C=C, ROW=ROW, E=64)
        _run(_ask, (F, parts), half, empty, mem.key, mem.value, mem.table, mem.idx, out, norm, None, None, None, mem.n, BACK=False, **ctx.sizes)
        whole = norm.logsumexp(-1)
        out = (out * (norm - whole[..., None]).exp()[..., None]).sum(3)
        ctx.save_for_backward(half, empty, out, whole)
        return out

    @staticmethod
    def backward(ctx, go):
        (q, empty, out, norm), mem, go, parts = ctx.saved_tensors, ctx.mem, go.float().contiguous(), ctx.sizes["PARTS"]
        dq, dempty = torch.empty(*q.shape[:3], parts, D + A, device=q.device), torch.empty(*empty.shape, parts, device=q.device)
        _run(_ask, (len(q), parts), q, empty, mem.key, mem.value, mem.table, mem.idx, out, norm, go, dq, dempty, mem.n, BACK=True, **ctx.sizes)
        mem.tape.append((q, norm, (go * out).sum(-1), go))
        return go.new_zeros(()), None, dq.sum(3), dempty.sum(3)


def attention(q, empty, mem):
    """The same questions' attention in the open, for reading them: [F, heads, M, 1 + n], the empty answer first."""
    k = torch.cat([mem.key.unflatten(-1, (-1, D)).transpose(1, 2), mem.table[mem.idx.clamp(min=0).long(), C:][:, None].expand(-1, q.shape[1], -1, -1)], -1).float()
    z = (q.float() @ k.transpose(-1, -2)).masked_fill(mem.idx[:, None, None] < 0, -torch.inf)
    return torch.cat([empty.float()[..., None], z], -1).softmax(-1)
