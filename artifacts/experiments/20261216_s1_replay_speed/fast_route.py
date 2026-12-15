"""PlaceMemory.route for one frame per stream (PlaceStream.read: L = 1, every frame valid), without the per-lane host
syncs. The canonical route loops over lanes and, in each, masks, takes `nonzero`, `unique` and `len`, each a device
-> host sync (about eight per lane per frame). Here the bookkeeping (unique poses, first sighting, old / recent /
supported) is computed for all lanes at once, with one sync for the per-lane pose counts; every floating-point score
is still computed per lane by the canonical expressions on tensors of the canonical shapes (same kernels, same
values), so the exact-tie rule (20261203_tie_rule) sees identical numbers. The selection then runs on lane-padded
tensors (padding is -inf at the end, so max and its first-index ties are unchanged).

install() patches saccade.model.PlaceMemory.route; frames with L > 1 (training chunks, full-episode encoding) keep
the canonical route. check=True runs both and asserts identical outputs on every call (parity test).
"""

import math

import torch

from saccade import model as M

_canonical = M.PlaceMemory.route
CALLS = {"fast": 0, "canonical": 0, "checked": 0}


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def route_one(self, seen, uid, ts, pos):
    loc, lag, dev = self.location, self.window + 1, seen.device
    if not hasattr(self, "_cells"):
        self._cells = loc.world.nonzero()[:, 0]
    cells, B = self._cells, seen.shape[0]
    supported = torch.zeros((B, 1), dtype=torch.bool, device=dev)
    keep = seen[..., 0] >= 0
    S = seen[keep]                                                     # [R, 4] lane-major
    if not len(S):
        return supported, None
    sl = torch.arange(B, device=dev)[:, None].expand(B, seen.shape[1])[keep]
    poses, inv = torch.unique(torch.cat([sl[:, None], S[:, [0, 2, 3]]], 1), dim=0, return_inverse=True)
    pl = poses[:, 0]                                                   # sorted by lane, then (episode, x, y)
    first = torch.full((len(poses),), torch.iinfo(torch.long).max, device=dev).scatter_reduce(0, inv, S[:, 1], "amin")
    qu, qt, qp = uid[:, 0], ts[:, 0], pos[:, 0]
    old = (poses[:, 1] == qu[pl]) & (first <= qt[pl] - lag)
    near = (S[:, 0] == qu[sl]) & (S[:, 1] < qt[sl]) & (S[:, 1] >= qt[sl] - self.recent)
    recent = torch.zeros(len(poses), device=dev).index_add_(0, inv, near.float()) > 0
    match = (old & (poses[:, 2:] == qp[pl]).all(-1)).long()
    supported[:, 0] = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, pl, match) > 0
    has = torch.zeros(B, dtype=torch.long, device=dev).index_add_(0, pl, old.long())
    counts, has = torch.stack([torch.bincount(pl, minlength=B), has]).tolist()     # the one bookkeeping sync
    if not any(has) or not len(cells):
        return supported, None
    offsets = [0]
    for c_ in counts:
        offsets.append(offsets[-1] + c_)
    Umax, w = max(counts), len(cells)
    VAL = torch.full((B, w, Umax), -math.inf, device=dev)
    SRC = torch.zeros((B, w, Umax), dtype=torch.long, device=dev)
    lanes = [b for b in range(B) if counts[b] and has[b]]
    for b in lanes:                                                    # canonical expressions and shapes, per lane
        lo, hi = offsets[b], offsets[b + 1]
        a, c = loc.sightings(loc.phase(qp[b:b + 1])), loc.sightings(loc.phase(poses[lo:hi, 2:]))
        n = max(1, 2 ** 24 // (a.shape[0] * a.shape[1] * c.shape[1]))
        val, src = zip(*[(a.flatten(0, 1) @ c[u:u + n].flatten(0, 1).T / loc.W.shape[0]).unflatten(0, a.shape[:2])
                         .unflatten(-1, (-1, c.shape[1])).max(-1) for u in range(0, len(c), n)])
        VAL[b, :, :hi - lo], SRC[b, :, :hi - lo] = torch.cat(val, -1)[0], torch.cat(src, -1)[0]
    idx = torch.arange(len(poses), device=dev) - torch.tensor(offsets[:-1], device=dev)[pl]
    pad = lambda x, fill: torch.full((B, Umax), fill, dtype=x.dtype, device=dev).index_put_((pl, idx), x)
    OLD, RECENT, FIRST = pad(old, False), pad(recent, False), pad(first, 0)
    PX, PY = pad(poses[:, 2], 0), pad(poses[:, 3], 0)
    computed = torch.zeros(B, dtype=torch.bool, device=dev)
    computed[lanes] = True
    best, donor = VAL.masked_fill(~OLD[:, None], -math.inf).max(-1)
    rival = VAL.masked_fill(~RECENT[:, None], -math.inf).amax(-1)
    bb, d = ((best.double() > self.null) & (best >= rival) & computed[:, None]).nonzero(as_tuple=True)
    if not len(bb):
        return supported, None
    u = donor[bb, d]
    rows = torch.stack([bb, torch.zeros_like(bb), cells[d], cells[SRC[bb, d, u]], FIRST[bb, u], PX[bb, u], PY[bb, u]], -1)
    # unchanged from the canonical route
    key, group = torch.unique(rows[:, [0, 1, 4]], dim=0, return_inverse=True)
    at = torch.full((len(key),), len(rows), device=dev).scatter_reduce(0, group, torch.arange(len(rows), device=dev), "amin")
    lanes_, counts_ = torch.unique_consecutive(key[:, 0], return_counts=True)
    ends = counts_.cumsum(0).tolist()
    bounds = [(l, e - c_, e) for l, c_, e in zip(lanes_.tolist(), counts_.tolist(), ends)]
    return supported, M.Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],
                                loc.phase(rows[at, 5:7]))


def same(x, y):
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, torch.Tensor):
        return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, list):
        return x == y
    return all(same(getattr(x, f), getattr(y, f)) for f in ("lane", "time", "dst", "src", "group", "bounds", "g_time", "g_phase"))


def install(check=False):
    def route(self, seen, uid, ts, pos, valid):
        if uid.shape[1] != 1:
            CALLS["canonical"] += 1
            return _canonical(self, seen, uid, ts, pos, valid)
        CALLS["fast"] += 1
        out = route_one(self, seen, uid, ts, pos)
        if check:
            assert bool(valid.all())
            ref = _canonical(self, seen, uid, ts, pos, valid)
            if not (same(out[0], ref[0]) and same(out[1], ref[1])):
                raise AssertionError(f"route mismatch at call {CALLS['fast']}")
            CALLS["checked"] += 1
        return out

    M.PlaceMemory.route = route


def uninstall():
    M.PlaceMemory.route = _canonical
