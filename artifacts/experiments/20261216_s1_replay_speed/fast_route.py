"""The pre-promotion PlaceMemory.route (saccade/model.py before 12-16), kept verbatim as the reference, and a checker
that runs it beside the canonical route on every call and asserts identical outputs (support, and every field of the
aligned reads, including the per-stream bounds).

install(check=True): canonical route, checked against the reference on every call (L = 1 replay and L > 1 chunks).
install_reference(): the reference route alone (the "before" side of a timing or output comparison).
"""

import math

import torch

from saccade import model as M
from saccade.model import Aligned

_canonical = M.PlaceMemory.route
CALLS = {"checked": 0, "L1": 0, "chunks": 0}


@torch.no_grad()
@torch.autocast("cuda", enabled=False)                               # scores in fp32: bf16 changes the route
def reference_route(self, seen, uid, ts, pos, valid):
    """Decision 6 item 4 for the frames [B, L] (episode uid, time ts, position pos [B, L, 2], valid) given each
    stream's sightings since its store's start, seen [B, E, 4] (episode, time, position; episode -1 = none). Returns
    whether each frame's own pose was first seen at least window + 1 frames earlier (the native read is supported)
    [B, L], and the aligned reads (Aligned, or None): every world cell whose best match among the poses first seen in
    time and their world cells passes the null and is at least as good as every sighting of the last `recent`
    frames (exact ties route: 20261203_tie_rule)."""
    loc, lag, dev = self.location, self.window + 1, seen.device
    cells = loc.world.nonzero()[:, 0]
    supported, found = torch.zeros_like(valid), []
    for b in range(len(seen)):
        e, q = seen[b][seen[b, :, 0] >= 0], valid[b].nonzero()[:, 0]
        if not len(e) or not len(q):
            continue
        poses, inv = torch.unique(e[:, [0, 2, 3]], dim=0, return_inverse=True)
        first = torch.full((len(poses),), torch.iinfo(torch.long).max, device=dev).scatter_reduce(0, inv, e[:, 1], "amin")
        qu, qt, qp = uid[b, q], ts[b, q], pos[b, q]
        old = (poses[None, :, 0] == qu[:, None]) & (first[None] <= qt[:, None] - lag)
        near = (e[None, :, 0] == qu[:, None]) & (e[None, :, 1] < qt[:, None]) & (e[None, :, 1] >= qt[:, None] - self.recent)
        recent = torch.zeros(len(q), len(poses), device=dev).index_add_(1, inv, near.float()) > 0
        supported[b, q] = (old & (poses[None, :, 1:] == qp[:, None]).all(-1)).any(-1)
        has = old.any(-1)
        if not has.any() or not len(cells):                         # nothing in time, or no world cells to align
            continue
        a, c = loc.sightings(loc.phase(qp[has])), loc.sightings(loc.phase(poses[:, 1:]))   # [Q, w, 2 PH], [U, w, 2 PH]
        n = max(1, 2 ** 24 // (a.shape[0] * a.shape[1] * c.shape[1]))   # poses per block: the score's memory bounded
        val, src = zip(*[(a.flatten(0, 1) @ c[u:u + n].flatten(0, 1).T / loc.W.shape[0]).unflatten(0, a.shape[:2])
                         .unflatten(-1, (-1, c.shape[1])).max(-1) for u in range(0, len(c), n)])
        val, src = torch.cat(val, -1), torch.cat(src, -1)            # [Q, w, U]: the best world cell of each pose
        best, donor = val.masked_fill(~old[has, None], -math.inf).max(-1)
        rival = val.masked_fill(~recent[has, None], -math.inf).amax(-1)
        i, d = ((best.double() > self.null) & (best >= rival)).nonzero(as_tuple=True)
        if not len(i):
            continue
        u = donor[i, d]
        found.append(torch.stack([torch.full_like(i, b), q[has][i], cells[d], cells[src[i, d, u]], first[u],
                                  poses[u, 1], poses[u, 2]], -1))
    if not found:
        return supported, None
    rows = torch.cat(found)
    key, group = torch.unique(rows[:, [0, 1, 4]], dim=0, return_inverse=True)       # (lane, time, donor's first time)
    at = torch.full((len(key),), len(rows), device=dev).scatter_reduce(0, group, torch.arange(len(rows), device=dev), "amin")
    lanes, counts = torch.unique_consecutive(key[:, 0], return_counts=True)
    ends = counts.cumsum(0).tolist()
    bounds = [(l, e - c, e) for l, c, e in zip(lanes.tolist(), counts.tolist(), ends)]
    return supported, Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],
                              loc.phase(rows[at, 5:7]))


def same(x, y):
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, torch.Tensor):
        return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, list):
        return x == y
    return all(same(getattr(x, f), getattr(y, f)) for f in ("lane", "time", "dst", "src", "group", "bounds", "g_time", "g_phase"))


def install(check=True):
    def route(self, seen, uid, ts, pos, valid):
        out = _canonical(self, seen, uid, ts, pos, valid)
        if check:
            ref = reference_route(self, seen, uid, ts, pos, valid)
            if not (same(out[0], ref[0]) and same(out[1], ref[1])):
                raise AssertionError(f"route mismatch at call {CALLS['checked'] + 1}, L = {uid.shape[1]}")
            CALLS["checked"] += 1
            CALLS["L1" if uid.shape[1] == 1 else "chunks"] += 1
        return out

    M.PlaceMemory.route = route


def install_reference():
    M.PlaceMemory.route = reference_route


def uninstall():
    M.PlaceMemory.route = _canonical
