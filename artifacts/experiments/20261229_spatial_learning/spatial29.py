"""Differentiable placement of earlier sightings. Hard membership is explicitly held fixed in the derivative.
The soft alternative interpolates across each cell edge. Reference implementation.
"""

from base29 import M, SP, GPU, torch
from torch.nn import functional as F
from contextlib import contextmanager
from unittest.mock import patch


def read(y, count, fresh, none, lie, key, kin, val, src, where, spans, pack, quality, nt, length, *new):
    """Separate reference. The denominator counts the whole match. A less reliable match contributes less to the answer."""
    if not isinstance(pack, tuple):
        raise TypeError("missing geometry")
    pair, window, trust = pack
    Q, H, P = count.shape
    T = key.shape[-1]
    dev = y.device
    cells = Q // len(where)
    src = src.long()
    i = torch.arange(Q, device=dev).repeat_interleave(spans[:, 1].long(), output_size=len(src))
    row = src // cells
    k, m, v = key[src].float(), kin[row].float(), val[src].float()
    if new:
        n = new[0].shape[1]
        frame = i // cells
        col = frame % length - (length - n)
        at = row - where[frame] + col
        own = torch.where((at >= 0) & (at < n) & (col >= 0))[0]
        b, c, d = (frame // length)[own], at[own], (src % cells)[own]
        k = k.index_put((own,), new[0][b, c, d].float())
        m = m.index_put((own,), new[1][b, c].float())
        v = v.index_put((own,), new[2][b, c, d].float())
    age = (where[i // cells] - row).clamp_min(1).float().log()
    newest = torch.full((Q,), torch.inf, device=dev).scatter_reduce(0, i, age, "amin")
    said = F.pad(
        torch.cat((pair.float(), torch.ones_like(age[:, None]), age[:, None]), 1),
        (0, lie.shape[-1] - pair.shape[-1] - 2),
    )
    liket = (y[i, :T].float() * k).unflatten(-1, (nt, -1)).sum(-1)
    likem = (y[i, T:].float() * m).unflatten(-1, (P - nt, -1)).sum(-1)
    z = (torch.cat([liket, likem], -1)[:, None] * count[i]).sum(-1) + (said[:, None] * lie[i]).sum(-1)
    z = z - (age - newest[i])[:, None] * fresh[i] + quality[row, None] + window[:, None]
    peak = none.detach().float().scatter_reduce(0, i[:, None].expand_as(z), z.detach(), "amax")
    base = (none - peak).exp()
    w = (z - peak[i]).exp()
    denom = base.index_add(0, i, w)
    probability = (w / denom[i]) * trust[:, None]

    def mix(x):
        return x.new_zeros((Q, H, x.shape[-1])).index_add(0, i, probability[..., None] * x[:, None])

    return mix(v), mix(said)


def grid_radius(view, cells):
    indices = torch.stack([cells % 9, cells // 9], -1)
    edge = indices[None, :, :, None, None] + view.new_tensor([0.0, 1.0])[None, None, None, :, None]
    normal = view[:, None, :2, None, :2] - edge * view[:, None, 2:3, None, :2]
    return 0.5 / normal.norm(dim=-1).amax((2, 3)).clamp_min(1e-5)


@torch.no_grad()
def membership(st, lane, row, pos, world, life, stop, shift, border):
    """Return a sorted list. A point on a transition can belong to two cells on each axis."""
    dev = row.device
    cap, S = st.world.shape[1], len(st.slots)
    r = torch.arange(stop, device=dev)
    v = SP.view(pos)
    ok = (st.world[lane, :stop] == world[:, None]) & (world[:, None] >= 0) & (r < row[:, None])
    ok &= (r < row[:, None] - st.window) | (st.life[lane, :stop] != life[:, None])
    i, r = torch.where(ok)
    pts = st.point[lane[i], r, :, :3] + F.pad(shift[i, r], (0, 1))[:, None]
    u, w = SP.project(v[i, None], pts)
    c = u.floor()

    def collect(q, original):
        a, s = torch.where((w > SP.NEAR) & ((q >= 0) & (q < 9)).all(-1) & original)
        ij = q[a, s]
        flat = (ij[:, 1] * 9 + ij[:, 0]).long()
        slot = st.slot[flat].long()
        keep = slot >= 0
        return ((i[a] * S + slot)[keep], ((lane[i[a]] * cap + r[a]) * S + s)[keep])

    base, src = collect(c, True)
    if border:
        edge = u - c - 0.5
        x, y = (edge.abs() > 0.5 - border).unbind(-1)
        step = edge.sign()
        qx = c.clone()
        qx[..., 0] += step[..., 0]
        qy = c.clone()
        qy[..., 1] += step[..., 1]
        others = [collect(qx, x), collect(qy, y), collect(c + step, x & y)]
        base = torch.cat([base, *(v[0] for v in others)])
        src = torch.cat([src, *(v[1] for v in others)])
        order = (base * (len(st.world) * cap * S) + src).argsort()
    else:
        order = base.argsort(stable=True)
    ix = base[order]
    counts = torch.bincount(ix, minlength=len(row) * S)
    return (
        src[order].int(),
        (lane * cap + row).int(),
        torch.stack([counts.cumsum(0) - counts, counts], -1).int().contiguous(),
        ix,
    )


def terms(st, pos, shift, variance, support, border, confidence=None):
    """Differentiate continuous feature scores, membership mass and projected reliability."""
    src, where, spans, ix = support
    s = src.long()
    S = len(st.slots)
    f = ix // S
    c = st.slots[ix % S]
    p = (s // S) % st.world.size(1)
    d = F.pad(shift[f, p], (0, 1))
    prior = st.point.flatten(0, 2)[s]
    x = torch.cat((prior[:, :3] + d, prior[:, 3:]), -1)
    v = SP.view(pos)
    u, w = SP.project(v[f], x[:, :3])
    center = torch.stack((c % 9, c // 9), -1).float() + 0.5
    off = u - center
    pair = (SP.terms(x, w, off, SP.eye(pos)[f], st.eye.flatten(0, 1)[s // S] + d) - st.scale[0]) / st.scale[1]
    if border:
        distance = ((0.5 + border - off.abs()) / (2 * border)).clamp(0, 1)
        win = (distance.square() * (3 - 2 * distance)).clamp_min(1e-8).log().sum(1)
    else:
        win = w * 0
    if confidence is not None:
        trust = confidence[f, p]
    elif variance is None:
        trust = torch.ones_like(w)
    else:
        radius = grid_radius(v, st.slots).flatten()[ix] * w
        trust = 1 - (1 + radius.square() / (4 * variance[f, p].clamp_min(1e-8))).reciprocal().square()
    return src, where, spans, (pair, win, trust)


class Dispatch:
    def __init__(self, shift, variance=None, border=0.0, confidence=None):
        self.shift = shift
        self.variance = variance
        self.border = border
        self.confidence = confidence
        self.members = None

    def project(self, st, lane, row, pos, world, life, stop):
        assert self.shift.shape[:2] == (len(row), stop)
        args = membership(st, lane, row, pos, world, life, stop, self.shift, self.border)
        self.members = args
        return terms(st, pos, self.shift, self.variance, args, self.border, self.confidence)

    @contextmanager
    def use(self, method=read):
        def candidates(st, *a):
            return self.project(st, *a)

        with (
            patch.object(M.PlaceStore, "candidates", candidates),
            patch.object(M.AS.Recall, "apply", staticmethod(method)),
        ):
            yield self
