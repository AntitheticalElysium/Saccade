"""Ragged placement and exact derivative for a frozen encoder and spatial writer.
Kept separate from Saccade. Compare with spatial29 and the actual AP1.6 kernel.
"""

from base29 import M, torch, SP, GPU, HERE
from kernel29 import _recall
from build_recall import generated
from torch.nn import functional as F
import triton
import triton.language as tl
from projection import _view
import spatial29 as R

assert generated() == (HERE / "kernel29.py").read_text()


class Kernel(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, win, trust, nt
    ):
        tensors = tuple(
            k.contiguous()
            for k in (y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, win, trust)
        )
        Q, H, P = count.shape
        T, wide = key.shape[1], lie.shape[2]
        assert pair.shape == (len(src), 10) and len(trust) == len(win) == len(src)
        yy = y.new_empty((Q, H, val.shape[1]), dtype=torch.float32)
        seen = y.new_empty((Q, H, wide), dtype=torch.float32)
        stats = y.new_empty((Q, H), dtype=torch.float32)
        ctx.spec = dict(
            TLEN=1,
            NEW=0,
            NS=Q // len(where),
            H=H,
            T=T,
            NT=nt,
            M=kin.shape[-1],
            NM=P - nt,
            D=val.shape[1],
            PAIR=10,
            WIDE=wide,
            TABLE=False,
            BLOCK=16,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _recall[(Q,)](*tensors, yy, seen, stats, *([None] * 10), BACK=False, **ctx.spec)
        ctx.save_for_backward(*tensors, yy, seen, stats)
        return yy, seen

    @staticmethod
    def backward(ctx, go, gs):
        a = ctx.saved_tensors
        inds = (0, 1, 2, 3, 4, 11, 13, 14)
        grads = [torch.empty_like(a[i], dtype=torch.float32) for i in inds]
        _recall[(len(a[0]),)](*a, go.contiguous(), gs.contiguous(), *grads, BACK=True, **ctx.spec)
        take = {i: j for j, i in enumerate(inds)}
        return tuple((grads[take[i]].to(a[i].dtype) if i in take else None) for i in range(16))


def read(y, count, fresh, none, lie, key, kin, val, src, where, spans, pack, quality, nt, length, *new):
    assert not any(x.requires_grad for x in (*new, key, kin, val, quality))
    pair, window, trust = pack
    return Kernel.apply(
        y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, window, trust, nt
    )


@triton.jit
def _pick(
    V,
    X,
    World,
    Life,
    Lane,
    Row,
    Which,
    Episode,
    Slot,
    Delta,
    Cells,
    Counts,
    Cap,
    Stop,
    S: tl.constexpr,
    WINDOW: tl.constexpr,
    BORDER: tl.constexpr,
    EX: tl.constexpr,
    ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    i = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    step = tile * BLOCK + k
    a = i * tl.num_programs(0) + tile
    lane = tl.load(Lane + i).to(tl.int32)
    now = tl.load(Row + i).to(tl.int32)
    end = tl.minimum(now, Stop)
    which = tl.load(Which + i)
    ep = tl.load(Episode + i)
    row = step // S
    if (tile * BLOCK < end * S) & (which >= 0):
        eligible = (row < end) & (tl.load(World + lane * Cap + row, row < end, -1) == which)
        ok = eligible & ((row < now - WINDOW) | (tl.load(Life + lane * Cap + row, row < end, -1) != ep))
        j = (lane * Cap * S + step) * 4
        sh = (i * Stop + row) * 2
        x = tl.load(X + j, ok, 0.0) + tl.load(Delta + sh, ok, 0.0)
        y = tl.load(X + j + 1, ok, 0.0) + tl.load(Delta + sh + 1, ok, 0.0)
        z = tl.load(X + j + 2, ok, 0.0)
        u, v, w = _view(V, i, x, y, z, ORDER)
        c = tl.floor(u)
        r = tl.floor(v)
        for t in tl.static_range(0, EX):
            a0 = (u - c) - 0.5
            b0 = (v - r) - 0.5
            cx = c + tl.where(a0 > 0, 1.0, -1.0) if t % 2 == 1 else c
            ry = r + tl.where(b0 > 0, 1.0, -1.0) if t >= 2 else r
            good = ok & (w > 0.05) & (cx >= 0) & (cx < 9) & (ry >= 0) & (ry < 9)
            if t % 2 == 1:
                good = good & (tl.abs(a0) > 0.5 - BORDER)
            if t >= 2:
                good = good & (tl.abs(b0) > 0.5 - BORDER)
            index = ry.to(tl.int32) * 9 + cx.to(tl.int32)
            dest = tl.load(Slot + index, good, -1).to(tl.int32)
            tl.store(Cells + (a * EX + t) * BLOCK + k, dest)
            tl.store(Counts + a * EX + t, tl.sum((dest >= 0).to(tl.int32), 0))
    else:
        for e in tl.static_range(0, EX):
            tl.store(Counts + a * EX + e, 0)


@triton.jit
def _list(Cells, Scan, Lane, Key, Src, Cap, Tiles, EX: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    begin, end = tl.load(Scan + i), tl.load(Scan + i + 1)
    if begin != end:
        slot = i // EX
        f = slot // Tiles
        j = tl.arange(0, BLOCK)
        cell = tl.load(Cells + i * BLOCK + j).to(tl.int32)
        legal = cell >= 0
        where = begin - 1 + tl.cumsum(legal.to(tl.int32), 0)
        src = tl.load(Lane + f).to(tl.int32) * Cap * S + (slot - f * Tiles) * BLOCK + j
        tl.store(Key + where, f * S + cell, legal)
        tl.store(Src + where, src, legal)


@torch.no_grad()
def membership(st, lane, row, pos, world, life, stop, shift, border):
    n, S = len(row), len(st.slots)
    cap = st.world.size(1)
    lane, row, world, life = (x.contiguous() for x in (lane, row, world, life))
    assert shift.is_contiguous() and shift.shape == (n, stop, 2)
    assert shift.dtype == st.point.dtype == pos.dtype == torch.float32 and st.point.is_contiguous()
    size = 256
    tiles = triton.cdiv(stop * S, size)
    extra = 4 if border else 1
    total = tiles * n * extra
    assert total * size < 2**31 and S <= 81
    cells = torch.empty(total * size, dtype=torch.int8, device=row.device)
    counts = torch.empty(total, device=row.device, dtype=torch.int32)
    _pick[(tiles, n)](
        SP.view(pos).contiguous(),
        st.point,
        st.world,
        st.life,
        lane,
        row,
        world,
        life,
        st.slot,
        shift,
        cells,
        counts,
        cap,
        stop,
        S,
        st.window,
        border,
        extra,
        1,
        size,
        num_warps=4,
        enable_fp_fusion=False,
    )
    scan = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    m = int(scan[-1])
    key = counts.new_empty(m)
    src = counts.new_empty(m)
    wh = (lane * cap + row).int()
    if m:
        _list[(total,)](cells, scan, lane, key, src, cap, tiles, extra, S, size, num_warps=4)
    del cells, counts, scan
    if border:
        scale = len(st.world) * cap * S
        sort = (key.long() * scale + src).argsort()
        ix = key[sort]
    else:
        ix, sort = key.sort(stable=True)
    start = torch.searchsorted(
        ix, torch.arange(n * S + 1, dtype=torch.int32, device=ix.device), out_int32=True
    )
    spans = torch.stack([start[:-1], start.diff()], 1)
    return src[sort], wh, spans, ix.long()


class Dispatch(R.Dispatch):
    def project(self, st, lane, row, pos, world, life, stop):
        args = membership(st, lane, row, pos, world, life, stop, self.shift, self.border)
        self.members = args
        return R.terms(st, pos, self.shift, self.variance, args, self.border, self.confidence)
