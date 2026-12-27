"""Location evidence in PLACE.md, independent of the specific controller.
Combine the two views before the dot product. Reduce every valid alternative,
including the 'nothing' logit. No backprop to the geometrical observation or
the discrete candidate set. The visual keys of both current and old rows learn.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _weight(
    Similarity,
    Frame,
    Point,
    Age,
    Available,
    Precision,
    Param,
    Bulk,
    Result,
    Log,
    Delta,
    DX,
    DP,
    DT,
    DS,
    Q,
    E: tl.constexpr,
    TILE: tl.constexpr,
    BACK: tl.constexpr,
    DIRECT: tl.constexpr,
    AGE: tl.constexpr,
):
    i = tl.program_id(0)
    b = i // (Q * 2)
    h = (i // Q) % 2
    a = i % Q
    f = b * Q + a
    idx = tl.arange(0, TILE)
    source = b * E + idx
    ok = (idx < E) & tl.load(Available + source, idx < E, 0).to(tl.int1)
    rx = tl.load(Frame + f * 3)
    ry = tl.load(Frame + f * 3 + 1)
    rz = tl.load(Frame + f * 3 + 2)
    m = tl.load(Point + b * 3 * E + idx, idx < E, 0.0)
    n = tl.load(Point + b * 3 * E + E + idx, idx < E, 0.0)
    v = tl.load(Point + b * 3 * E + 2 * E + idx, idx < E, 0.0)
    if DIRECT:
        dist = (m - rx) * (m - rx) + (n - ry) * (n - ry) + (v - rz) * (v - rz)
    else:
        dist = tl.maximum(
            (m * m + n * n + v * v) + (rx * rx + ry * ry + rz * rz) - 2.0 * (m * rx + n * ry + v * rz), 0.0
        )
    old = tl.load(Age + b * 2 * E + idx, idx < E, 0.0)
    var = tl.load(Age + b * 2 * E + E + idx, idx < E, 0.0)
    sharp = tl.load(Param + h * 4)
    fresh = tl.load(Param + h * 4 + 1)
    sure = tl.load(Param + h * 4 + 2)
    empty = tl.load(Param + h * 4 + 3)
    spread = tl.load(Precision + f * 2 + h)
    bulk = tl.load(Bulk + b)
    sim = tl.load(Similarity + i * E + idx, idx < E, 0.0)
    score = sharp * sim - spread * dist + (bulk - fresh * old - sure * var)
    ix = (f * 2 + h) * 10
    if not BACK:
        top = tl.max(tl.where(ok, score, -1.0e30), 0)
        mass = tl.where(ok, tl.exp(score - top), 0.0)
        z = tl.sum(mass, 0)
        normal = top + tl.log(tl.maximum(z, 1.0))
        # Stable definition for a completely empty prior.
        found = tl.where(z > 0, tl.sigmoid(normal - empty), 0.0)
        tl.store(Log + i, normal)
        weights = tl.where(ok, tl.exp(score - normal), 0.0)
        tl.store(Result + ix, found)
        tl.store(Result + ix + 1, tl.sum(weights * m, 0))
        tl.store(Result + ix + 2, tl.sum(weights * n, 0))
        tl.store(Result + ix + 3, tl.sum(weights * v, 0))
        tl.store(Result + ix + 4, tl.sum(weights * (m * m), 0))
        tl.store(Result + ix + 5, tl.sum(weights * (n * n), 0))
        tl.store(Result + ix + 6, tl.sum(weights * (m * n), 0))
        tl.store(Result + ix + 7, tl.sum(weights * old, 0))
        tl.store(Result + ix + 8, tl.sum(weights * var, 0))
        tl.store(Result + ix + 9, tl.sum(weights * sim, 0))
    else:
        normal = tl.load(Log + i)
        found = tl.load(Result + ix)
        df = tl.load(Delta + ix) * found * (1.0 - found)
        dot = tl.full((), 0.0, tl.float32)
        for j in tl.static_range(1, 10):
            dot += tl.load(Delta + ix + j) * tl.load(Result + ix + j)
        g = tl.load(Delta + ix + 1) * m + tl.load(Delta + ix + 2) * n + tl.load(Delta + ix + 3) * v
        g += (
            tl.load(Delta + ix + 4) * (m * m)
            + tl.load(Delta + ix + 5) * (n * n)
            + tl.load(Delta + ix + 6) * m * n
        )
        g += tl.load(Delta + ix + 7) * old + tl.load(Delta + ix + 8) * var + tl.load(Delta + ix + 9) * sim
        weights = tl.where(ok, tl.exp(score - normal), 0.0)
        dz = weights * (df + g - dot)
        dx = tl.load(Delta + ix + 9) * weights + dz * sharp
        tl.store(DX + i * E + idx, dx, idx < E)
        if AGE:
            tl.store(DT + i * E + idx, weights * tl.load(Delta + ix + 7) - dz * fresh, idx < E)
            tl.store(DS + i * E + idx, weights * tl.load(Delta + ix + 8) - dz * sure, idx < E)
        # Five separate adjoints, one vector per query. No floating point atomics.
        jx = (f * 2 + h) * 5
        tl.store(DP + jx, tl.sum(dz * sim, 0))
        tl.store(DP + jx + 1, -tl.sum(dz * old, 0))
        tl.store(DP + jx + 2, -tl.sum(dz * var, 0))
        tl.store(DP + jx + 3, -df)
        tl.store(DP + jx + 4, -tl.sum(dz * dist, 0))


def apply(a, b, x, y, w, g, ok, bulk, param, out, log, dy=None, age=False):
    n, h, q, d = a.shape
    e = b.shape[1]
    assert h == 2 and d == 32 and 0 < e <= 8192
    # Dense inner products are faster here than computing all subsets of
    # the pairwise geometry in the forward and again in autograd.
    sim = torch.bmm(a.flatten(1, 2), b.mT)
    other = dy is not None
    ds = torch.empty_like(sim) if other else None
    dp = x.new_empty((n, q, 2, 5)) if other else None
    dt, dsigma = (torch.empty_like(sim) for _ in range(2)) if age else (None, None)
    _weight[(n * 2 * q,)](
        sim,
        x,
        y,
        g,
        ok,
        w,
        param,
        bulk,
        out,
        log,
        dy,
        ds,
        dp,
        dt,
        dsigma,
        q,
        e,
        triton.next_power_of_2(e),
        other,
        True,
        age,
        num_warps=4 if e <= 4096 else 8,
        enable_fp_fusion=False,
    )
    if other:
        del sim
        da = torch.bmm(ds, b).view_as(a)
        db = torch.bmm(ds.mT, a.flatten(1, 2))
        daxis = torch.stack((dt.sum(1), dsigma.sum(1)), 1) if age else None
        return da, db, dp[..., 4], dp[..., :4].sum((0, 1)), daxis


class Match(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        a, b, x, y, w, g, ok, bulk, param = values = tuple(v.contiguous() for v in inputs)
        n, _, q, _ = a.shape
        assert x.shape == (n, q, 3) and x.dtype == a.dtype == b.dtype == torch.float
        assert y.shape == (n, 3, b.shape[1]) and g.shape == (n, 2, b.shape[1])
        assert w.shape == (n, q, 2) and ok.shape == (n, b.shape[1]) and param.shape == (2, 4)
        out = x.new_empty(n, q, 2, 10)
        log = x.new_empty(n, 2, q)
        apply(*values, out, log)
        ctx.save_for_backward(*values, out, log)
        return out

    @staticmethod
    def backward(ctx, dy):
        da, db, dh, dparam, daxis = apply(*ctx.saved_tensors, dy.contiguous(), ctx.needs_input_grad[5])
        return da, db, None, None, dh, daxis, None, None, dparam


def ask(self, r, p, q, h, m, k, a, ok, bulk):
    assert not any(v.requires_grad for v in (p, m, bulk))
    assert q.shape[-1] == k.shape[-1] == 32
    with torch.autocast(q.device.type, enabled=False):
        spread = self.lean[r].float().softmax(-1)
        fused = (q.float().unflatten(-1, (2, 16))[:, None] * spread[:, None, :, None]).flatten(-2)
        param = torch.stack(
            [self.sharp[r].float().exp(), self.fresh[r].float(), self.sure[r].float(), self.none[r].float()],
            -1,
        )
        return Match.apply(
            fused, k.float(), p.float(), m.float().mT, h.float(), a.float().mT, ok, bulk.float(), param
        )
