"""Exact eligibility and stable order for the maze's ragged camera reads.
Visibility is compacted before computing the ten pair features. One output
length is read by the host per batch. Source indexing retains full capacity.
"""

import torch, os
import triton
import triton.language as tl
import torch.nn.functional as F


@triton.jit
def _dist(a, b, c, d, x, y, z, ORDER: tl.constexpr):
    p = a * x
    q = b * y
    r = c * z
    if ORDER == 0:
        return (p + q) + r + d
    elif ORDER == 1:
        return (p + r) + q + d
    else:
        return p + (q + r) + d


@triton.jit
def _view(V, i, x, y, z, ORDER: tl.constexpr):
    a = V + i * 12
    raw = _dist(tl.load(a), tl.load(a + 1), tl.load(a + 2), tl.load(a + 3), x, y, z, ORDER)
    b = _dist(tl.load(a + 4), tl.load(a + 5), tl.load(a + 6), tl.load(a + 7), x, y, z, ORDER)
    depth = _dist(tl.load(a + 8), tl.load(a + 9), tl.load(a + 10), tl.load(a + 11), x, y, z, ORDER)
    w = tl.maximum(depth, 0.05)
    return tl.div_rn(raw, w), tl.div_rn(b, w), depth


@triton.jit
def _find(
    View,
    Point,
    World,
    Life,
    Lane,
    Row,
    Which,
    Episode,
    Slot,
    Cell,
    Count,
    Cap,
    Stop,
    S: tl.constexpr,
    WINDOW: tl.constexpr,
    ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    i = tl.program_id(1)
    k = tl.arange(0, BLOCK)
    step = block * BLOCK + k
    idx = (i * tl.num_programs(0) + block) * BLOCK + k
    first = tl.load(Lane + i).to(tl.int32) * Cap
    now = tl.load(Row + i).to(tl.int32)
    win = tl.load(Which + i)
    same = tl.load(Episode + i)
    row = step // S
    end = tl.minimum(now, Stop)
    if (block * BLOCK < end * S) & (win >= 0):
        old = (row < end) & (tl.load(World + first + row, row < end, -1) == win)
        old = old & ((row < now - WINDOW) | (tl.load(Life + first + row, row < end, -1) != same))
        j = (first * S + step) * 4
        x = tl.load(Point + j, old, 0.0)
        y = tl.load(Point + j + 1, old, 0.0)
        z = tl.load(Point + j + 2, old, 0.0)
        a, b, w = _view(View, i, x, y, z, ORDER)
        on = old & (w > 0.05) & (a >= 0.0) & (b >= 0.0) & (a < 9.0) & (b < 9.0)
        image = b.to(tl.int32) * 9 + a.to(tl.int32)
        cell = tl.load(Slot + image, on, -1).to(tl.int32)
        tl.store(Cell + idx, cell)
        n = tl.sum((cell >= 0).to(tl.int32), 0)
    else:
        n = 0
    tl.store(Count + i * tl.num_programs(0) + block, n)


@triton.jit
def _pack(Cell, Offset, Lane, Key, Src, Cap, NTiles, S: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    first = tl.load(Offset + j)
    end = tl.load(Offset + j + 1)
    if first != end:
        i = j // NTiles
        lane = tl.load(Lane + i).to(tl.int32)
        a = tl.arange(0, BLOCK)
        cell = tl.load(Cell + j * BLOCK + a).to(tl.int32)
        yes = cell >= 0
        at = tl.cumsum(yes.to(tl.int32), 0) + first - 1
        src = lane * Cap * S + (j - i * NTiles) * BLOCK + a
        tl.store(Key + at, i * S + cell, yes)
        tl.store(Src + at, src, yes)


@triton.jit
def _terms(
    View, Point, Eye, Past, Key, Src, Order, Scale, Final, Pair, Total, S: tl.constexpr, ORDER: tl.constexpr, BLOCK: tl.constexpr
):
    # The output is ordered by target, stable among the candidate sources.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < Total
    q = tl.load(Key + i, ok, 0) // S
    j = tl.load(Order + i, ok, 0).to(tl.int32)
    src = tl.load(Src + j)
    tl.store(Final + i, src, ok)
    x = tl.load(Point + src * 4)
    y = tl.load(Point + src * 4 + 1)
    z = tl.load(Point + src * 4 + 2)
    d = tl.load(Point + src * 4 + 3)
    u, v, w = _view(View, q, x, y, z, ORDER)
    du = u - tl.floor(u) - 0.5
    dv = v - tl.floor(v) - 0.5
    t = src // S
    ax = x - tl.load(Eye + q * 3)
    ay = y - tl.load(Eye + q * 3 + 1)
    az = z - tl.load(Eye + q * 3 + 2)
    bx = x - tl.load(Past + t * 3)
    by = y - tl.load(Past + t * 3 + 1)
    bz = z - tl.load(Past + t * 3 + 2)
    da = tl.maximum(tl.sqrt_rn(ax * ax + ay * ay + az * az), 1.0e-12)
    db = tl.maximum(tl.sqrt_rn(bx * bx + by * by + bz * bz), 1.0e-12)
    ax = tl.div_rn(ax, da)
    ay = tl.div_rn(ay, da)
    az = tl.div_rn(az, da)
    bx = tl.div_rn(bx, db)
    by = tl.div_rn(by, db)
    bz = tl.div_rn(bz, db)
    dp = tl.log(w)
    rel = tl.log(tl.div_rn(d, w))
    features = (dp, dp * dp, rel, rel * rel, du * du + dv * dv, rel * dp, ax * bx + ay * by + az * bz, ax * by - ay * bx, du, dv)
    for col in tl.static_range(0, 10):
        s = tl.load(Scale + col)
        std = tl.load(Scale + col + 10)
        tl.store(Pair + i * 10 + col, tl.div_rn(features[col] - s, std + tl.full((BLOCK,), 0.0, tl.float32)), ok)


def fast(reference):
    @torch.no_grad()
    def candidates(self, lane, row, pos, world, life, stop):
        from saccade import space as sp

        if not row.is_cuda or not stop or not len(row):
            return reference(self, lane, row, pos, world, life, stop)
        cap, S, Fm = self.world.shape[1], len(self.slots), len(row)
        assert S <= 81 and self.scale.shape == (2, 10) and sp.NEAR == 0.05
        assert all(x.is_contiguous() for x in (self.point, self.world, self.life, self.eye, self.scale, self.slot))
        lane, row, world, life = (x.contiguous() for x in (lane, row, world, life))
        view, now = sp.view(pos).contiguous(), sp.eye(pos).contiguous()
        dev = row.device
        order = int(os.environ.get("QS_ORDER", "1"))
        block = 256
        tiles = triton.cdiv(stop * S, block)
        assert tiles * Fm * block < 2**31
        buf = torch.empty(tiles * Fm * block, device=dev, dtype=torch.int8)
        count = torch.empty(tiles * Fm, device=dev, dtype=torch.int32)
        _find[(tiles, Fm)](
            view,
            self.point,
            self.world,
            self.life,
            lane,
            row,
            world,
            life,
            self.slot,
            buf,
            count,
            cap,
            stop,
            S,
            self.window,
            order,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        offset = F.pad(count.cumsum(0, dtype=torch.int32), (1, 0))
        total = int(offset[-1])
        where = (lane * cap + row).int()
        src = count.new_empty(total)
        if total == 0:
            return src, where, count.new_zeros((Fm * S, 2)), view.new_empty((0, 10))
        key = count.new_empty(total)
        _pack[(tiles * Fm,)](buf, offset, lane, key, src, cap, tiles, S, block, num_warps=4)
        del buf, count, offset
        sorted_key, ix = key.sort(stable=True)
        q = torch.arange(Fm * S + 1, device=dev, dtype=torch.int32)
        start = torch.searchsorted(sorted_key, q, out_int32=True)
        spans = torch.stack((start[:-1], start[1:] - start[:-1]), -1)
        final, pair = src.new_empty(total), view.new_empty((total, 10))
        _terms[(triton.cdiv(total, 128),)](
            view,
            self.point,
            now,
            self.eye,
            sorted_key,
            src,
            ix,
            self.scale,
            final,
            pair,
            total,
            S,
            order,
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return final, where, spans, pair

    return candidates
