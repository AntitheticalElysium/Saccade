"""Streaming learned-clock retrieval over ordinal lists of calibrated sightings."""

import torch, triton
import triton.language as tl
from common import *


@triton.jit
def _scan(
    Q,
    C,
    Bias,
    Empty,
    K,
    V,
    Src,
    Where,
    Offsets,
    Sim,
    Conf,
    W,
    Cout,
    O,
    Stats,
    GO,
    DQ,
    DC,
    DB,
    DE,
    DW,
    Edge,
    Dest,
    WORLD,
    TLEN: tl.constexpr,
    NEW: tl.constexpr,
    NS: tl.constexpr,
    ACTIVE: tl.constexpr,
    HEADS: tl.constexpr,
    SOFT: tl.constexpr,
    REL: tl.constexpr,
    BWD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    head = tl.program_id(1)
    ih = i * HEADS + head
    a = tl.arange(0, 16)
    f = tl.arange(0, 32)
    r = tl.arange(0, BLOCK)
    idx = i // NS
    camera = i % NS
    t = tl.load(Where + idx)
    base = tl.load(Offsets + i * 2)
    count = tl.load(Offsets + i * 2 + 1)
    q = tl.load(Q + ih * 16 + a).to(tl.float32)
    qc = tl.load(C + ih * 32 + f)
    qb = tl.load(Bias + ih)
    blank = tl.load(Empty + ih).to(tl.float32)
    wa = tl.load(W + f * 2)
    ws = tl.load(W + f * 2 + 1)
    wb = tl.load(Cout + f)
    sm = head < SOFT
    peak = blank
    denom = 1.0
    cum = 0.0
    acc = tl.full((16,), 0.0, tl.float32)
    if BWD:
        go = tl.load(GO + ih * 16 + a)
        ans = tl.load(O + ih * 16 + a)
        total = tl.sum(go * ans, 0)
        logz = tl.load(Stats + ih)
        dc = tl.full((32,), 0.0, tl.float32)
        db = 0.0
        d0 = tl.full((32,), 0.0, tl.float32)
        d1 = tl.full((32,), 0.0, tl.float32)
        d2 = tl.full((32,), 0.0, tl.float32)
        used = 0.0
    for start in range(0, count, BLOCK):
        valid = start + r < count
        off = tl.load(Src + base + count - 1 - start - r, valid, other=0)
        # ID of the source relative to the batch's history.
        frame = off // NS
        age = tl.log(tl.maximum(1, t - frame).to(tl.float32))
        sim = tl.load(Sim + (off % NS) * NS + camera)
        x = age[:, None] * wa[None, :] + sim[:, None] * ws[None, :] + wb[None, :]
        s = tl.sigmoid(x)
        hid = x * s
        key = tl.load(K + (off[:, None] * HEADS + head) * 16 + a[None, :], valid[:, None], other=0.0).to(
            tl.float32
        )
        val = tl.load(V + off[:, None] * 16 + a[None, :], valid[:, None], other=0.0).to(tl.float32)
        score = (tl.sum(key * q[None, :], 1) + tl.sum(hid * qc[None, :], 1) + qb) * 0.25
        if REL:
            score += tl.load(Conf + frame, valid, other=0.0)
        z = tl.where(valid, score, -float("inf"))
        if sm:
            if BWD:
                w = tl.exp(z - logz)
            else:
                mx = tl.maximum(peak, tl.max(z, 0))
                adjust = tl.exp(peak - mx)
                w = tl.exp(z - mx)
                denom = denom * adjust + tl.sum(w, 0)
                acc = acc * adjust
                peak = mx
        else:
            sp = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
            # Exclusive running refusal mass of the more recent sightings.
            run = tl.cumsum(sp, 0)
            w = tl.sigmoid(z) * tl.exp(-cum - (run - sp))
            cum += tl.sum(sp, 0)
        if BWD:
            g = w * tl.sum(go[None, :] * val, 1)
            if sm:
                dz = g - w * total
            else:
                wanted = total - used - (tl.cumsum(g, 0) - g)
                dz = g - tl.sigmoid(z) * wanted
                used += tl.sum(g, 0)
            dz *= 0.25
            acc += tl.sum(dz[:, None] * key, 0)
            dc += tl.sum(dz[:, None] * hid, 0)
            db += tl.sum(dz, 0)
            dx = dz[:, None] * qc[None, :] * s * (1.0 + x * (1.0 - s))
            d0 += tl.sum(dx * age[:, None], 0)
            d1 += tl.sum(dx * sim[:, None], 0)
            d2 += tl.sum(dx, 0)
            if ACTIVE:
                # Only current-chunk writes have attached gradients. At most one
                # correspondence at a place per acquired frame and no duplicates.
                lane = idx // TLEN
                u = frame - (lane + 1) * WORLD + NEW
                col = idx % TLEN - (TLEN - NEW)
                use = valid & (u >= 0) & (u < NEW) & (col >= 0)
                edge = ((lane * NEW + u) * NS + off % NS) * NEW + col
                if head == 0:
                    tl.store(Dest + edge, i, use)
                tl.store(Edge + edge * 8 + head, dz, use)
                tl.store(Edge + edge * 8 + 4 + head, w, use)
        else:
            acc += tl.sum(w[:, None] * val, 0)
    if BWD:
        tl.store(DQ + ih * 16 + a, acc)
        tl.store(DC + ih * 32 + f, dc)
        tl.store(DB + ih, db)
        tl.store(DE + ih, tl.where(sm, -tl.exp(blank - logz) * total, 0.0))
        tl.store(DW + ih * 96 + f, d0)
        tl.store(DW + ih * 96 + 32 + f, d1)
        tl.store(DW + ih * 96 + 64 + f, d2)
    else:
        tl.store(O + ih * 16 + a, tl.where(sm, acc / denom, acc))
        tl.store(Stats + ih, tl.where(sm, peak + tl.log(denom), 0.0))


@triton.jit
def _sources(Q, GO, Edge, Dest, DK, DV, NEW: tl.constexpr, NS: tl.constexpr, BL: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    a = tl.arange(0, 16)
    r = tl.arange(0, BL)
    dk = tl.full((16,), 0.0, tl.float32)
    dv = tl.full((16,), 0.0, tl.float32)
    # Each target moment contributes once. A given source precedes all of its queries.
    first = (i // NS) % NEW + 1
    for start in range(first, NEW, BL):
        u = i * NEW + start + r
        d = tl.load(Dest + u, start + r < NEW, other=-1)
        good = d >= 0
        ds = tl.load(Edge + u * 8 + h, good, other=0.0)
        v = tl.load(Edge + u * 8 + h + 4, good, other=0.0)
        q = tl.load(Q + (d[:, None] * 4 + h) * 16 + a[None, :], good[:, None], other=0.0).to(tl.float32)
        g = tl.load(GO + (d[:, None] * 4 + h) * 16 + a[None, :], good[:, None], other=0.0)
        dk += tl.sum(ds[:, None] * q, 0)
        dv += tl.sum(v[:, None] * g, 0)
    tl.store(DK + (i * 4 + h) * 16 + a, dk)
    tl.store(DV + (i * 4 + h) * 16 + a, dv)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, c, bias, empty, key, val, src, where, offsets, sim, conf, w, cb, soft, length, new, n
    ):
        a = (q, c, bias, empty, key, val, src, where, offsets, sim, conf, w, cb)
        assert all(x.is_contiguous() for x in a)
        out = torch.empty_like(q, dtype=torch.float32)
        acc = torch.empty_like(empty, dtype=torch.float32)
        flags = dict(
            TLEN=length,
            NEW=new,
            NS=N,
            ACTIVE=new > 0,
            HEADS=4,
            SOFT=soft,
            REL=conf.numel() > 0,
            BLOCK=32,
            num_warps=2,
        )
        _scan[(len(q), 4)](*a, out, acc, *([None] * 8), n, BWD=False, **flags)
        ctx.save_for_backward(*a, out, acc)
        ctx.flags, ctx.n = flags, n
        return out

    @staticmethod
    def backward(ctx, go):
        q, c, bias, empty, key, val, src, where, offsets, sim, conf, w, cb, out, acc = ctx.saved_tensors
        flags = ctx.flags
        go = go.contiguous()
        dq = torch.empty_like(q, dtype=torch.float32)
        dc = torch.empty_like(c)
        db = torch.empty_like(bias)
        de = torch.empty_like(empty, dtype=torch.float32)
        dw = torch.empty((len(q) * 4, 3, 32), device=q.device)
        new = flags["NEW"]
        n = ctx.n
        if new:
            b = len(q) // N // flags["TLEN"]
            dest = torch.full((b * new * N, new), -1, device=q.device, dtype=torch.int32)
            edges = torch.empty((b * new * N, new, 8), device=q.device)
        else:
            dest = edges = None
        _scan[(len(q), 4)](*ctx.saved_tensors, go, dq, dc, db, de, dw, edges, dest, n, BWD=True, **flags)
        dg = dw.sum(0)
        dk = dv = None
        if new:
            da = torch.empty((b * new * N, 4, 16), device=q.device)
            dn = torch.empty_like(da)
            _sources[(len(da), 4)](q, go, edges, dest, da, dn, NEW=new, NS=N, BL=32, num_warps=2)
            dk = F.pad(da.view(b, new, N, 64), (0, 0, 0, 0, n - new, 0)).reshape(-1, 64).to(key.dtype)
            dv = F.pad(dn.sum(1).view(b, new, N, 16), (0, 0, 0, 0, n - new, 0)).reshape(-1, 16).to(val.dtype)
        return (
            dq.to(q.dtype),
            dc,
            db,
            de.to(empty.dtype),
            dk,
            dv,
            None,
            None,
            None,
            None,
            None,
            dg[:2].T.contiguous(),
            dg[2],
            None,
            None,
            None,
            None,
        )


def similarity():
    # A given source slot and destination slot determine the relative translation.
    delta = layout.OFF[None] - layout.OFF[:, None]
    idx = np.arange(N)[None]
    return gpu((5 * (R.CAL[delta[:, :, 0] + 63, delta[:, :, 1] + 63, idx] - 0.8)).astype("f"))


def offsets(xs, ts, n):
    cols = []
    src = []
    stamp = []
    shift = 0
    for i, (x, ti) in enumerate(zip(xs, ts)):
        a = x.ix.start[ti.clip(0)]
        b = x.ix.count[ti.clip(0)]
        cols.append(np.stack([a + shift, b * (ti >= 0)[:, None]], 2).reshape(-1, 2))
        src.append(x.ix.src + i * n * N)
        stamp.append(ti + i * n)
        shift += len(x.ix.src)
    return tuple(gpu(np.concatenate(a).astype("i4")) for a in (src, stamp, cols))


def apply(h, q, null, key, val, index, sim, conf, steps, new, n):
    with torch.autocast("cuda", enabled=False):
        q = q.reshape(-1, 4, 16).contiguous()
        proj = h.clock[2]
        z = torch.einsum("nhd,hdk->nhk", q.float(), proj.weight.view(4, 16, 32)).contiguous()
        b = (q.float() * proj.bias.view(1, 4, 16)).sum(-1).contiguous()
        linear = h.clock[0]
        return Attention.apply(
            q,
            z,
            b,
            null.contiguous(),
            key,
            val.contiguous(),
            *index,
            sim,
            conf,
            linear.weight,
            linear.bias,
            h.soft,
            steps,
            new,
            n,
        )


class Fast(SpatialRun):
    def __init__(self, m, db, xs, ts, fix, how="on", new=0):
        M.PlaceReads.__init__(self, m.denoiser.place, {})
        self.fix, self.head, self.how = fix, m.visual, how
        if how == "deny":
            return
        assert how == "on"
        self.n = db.t
        self.key = db.rows["visual_key"].reshape(-1, 64)
        self.value = db.rows["sensory"].reshape(-1, 4, 16)
        self.index = offsets(xs, ts, db.t)
        if not hasattr(self.head, "sim"):
            self.head.sim = similarity()
        self.conf = self.key.new_empty((0,))
        self.steps, self.new = ts.shape[1], new

    def compute(self, x, s):
        h = self.head
        a = x[:, :, h.slots].float().flatten(0, 2)
        q = h.query(a)
        null = h.miss(q)
        y = apply(
            h, q, null, self.key, self.value[:, s], self.index, h.sim, self.conf, self.steps, self.new, self.n
        )
        z = torch.einsum("chj,hkj->ck", y, h.output[s])
        buf = z.new_zeros((*self.fix.shape[:2], M.NT, 16))
        buf[:, :, h.slots] = z.view(*self.fix.shape[:2], N, 16)
        return buf
