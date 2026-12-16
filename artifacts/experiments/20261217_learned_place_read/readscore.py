"""Learned retrieval among the earlier views of one place (arm; patches saccade.model, AGENT.md decision 6 item 4).

Canonical AP1 reads each aligned cell from ONE earlier pose: the one whose sighting of the cell has the best location
score (`PlaceMemory.route`, `val.max(-1)`). Many poses see the same cell; their scores differ only by residuals of the
learned camera offsets, so time plays no part in which view is read (Codex, 20261217_memory_in_action/MECHANISMS.md:
135 of 568 stale changed cells).

Here every earlier pose whose sighting passes the same null is a candidate, and the cell reads the softmax-weighted
blend of the candidates' store reads. The weight is a learned linear score of two facts about each candidate view:
  f1 = (location score - null) / (1 - null)   how well it matches this place (in [0, 1] for candidates)
  f2 = log(frames since that pose's latest stored sighting)   (ages >= window + 1; log, as time cells: Cao et al. 2022)
The two coefficients start at zero (an even blend), carry no sign constraint, and are trained by the world's own loss
through the blend: the read is differentiable in the weights, so G1's gradient reaches them exactly. No extra target.
Unchanged: which cells are aligned (the best candidate passes the null and is at least as good as every recent
sighting: the temporal cache keeps those), the native and empty reads, the stores and their writes.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from saccade import model as M


@dataclass
class Candidates(M.Aligned):
    feat: torch.Tensor = None      # [rows, 2] (f1, f2)
    seg: torch.Tensor = None       # [rows] the row's (lane, time, dst) segment
    s_lane: torch.Tensor = None    # [segments]
    s_time: torch.Tensor = None
    s_dst: torch.Tensor = None


def install(model, value=(0.0, 0.0)):
    """Adds the two coefficients to the place memory (once) and patches the read."""
    mem = model.denoiser.place
    if not hasattr(mem, "retrieval"):
        mem.retrieval = nn.Parameter(torch.tensor(value, dtype=torch.float32, device=mem.location.W.device))
    M.PlaceMemory.route = route
    M.PlaceMemory.chunk = chunk
    M.PlaceStream.read = stream_read
    return mem.retrieval


def weights(mem, a):
    """Softmax of the learned score within each (lane, time, dst) segment."""
    s = a.feat @ mem.retrieval.float()
    n = len(a.s_dst)
    top = torch.full((n,), -math.inf, device=s.device).scatter_reduce(0, a.seg, s.detach(), "amax")
    e = (s - top[a.seg]).exp()
    return e / torch.zeros(n, device=s.device).index_add(0, a.seg, e)[a.seg]


def blend(mem, a, rows):
    """rows [..., R, c] -> per segment [..., S, c], weighted."""
    w = weights(mem, a).to(rows.dtype)
    out = torch.zeros(*rows.shape[:-2], len(a.s_dst), rows.shape[-1], device=rows.device, dtype=rows.dtype)
    return out.index_add(-2, a.seg, rows * w[:, None])


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def route(self, seen, uid, ts, pos, valid):
    """PlaceMemory.route with every null-passing earlier pose kept as a candidate (canonical: the best one only)."""
    loc, lag, dev, B = self.location, self.window + 1, seen.device, len(seen)
    cells, supported = loc.world.nonzero()[:, 0], torch.zeros_like(valid)
    keep = seen[..., 0] >= 0
    sb, e = torch.arange(B, device=dev)[:, None].expand_as(keep)[keep], seen[keep]
    qb, ql = valid.nonzero(as_tuple=True)
    if not len(e) or not len(qb):
        return supported, None
    poses, inv = torch.unique(torch.cat([sb[:, None], e[:, [0, 2, 3]]], 1), dim=0, return_inverse=True)
    first = torch.full((len(poses),), torch.iinfo(torch.long).max, device=dev).scatter_reduce(0, inv, e[:, 1], "amin")
    pb = poses[:, 0]
    nU, nE, nQ = (torch.bincount(x, minlength=B) for x in (pb, sb, qb))
    mU, mE, mQ = torch.stack([nU.max(), nE.max(), nQ.max()]).tolist()
    iu, ie, iq = (torch.arange(len(x), device=dev) - (n.cumsum(0) - n)[x] for x, n in ((pb, nU), (sb, nE), (qb, nQ)))
    pad = lambda x, b, i, m: torch.zeros((B, m, *x.shape[1:]), dtype=x.dtype, device=dev).index_put_((b, i), x)
    P_ep, P_xy, P_first, P_ok = (pad(x, pb, iu, mU) for x in (poses[:, 1], poses[:, 2:], first, pb >= 0))
    S_ep, S_t, S_u, S_ok = (pad(x, sb, ie, mE) for x in (e[:, 0], e[:, 1], iu[inv], sb >= 0))
    Q_u, Q_t, Q_p, Q_l, Q_ok = (pad(x, qb, iq, mQ) for x in (uid[qb, ql], ts[qb, ql], pos[qb, ql], ql, qb >= 0))
    old = (P_ep[:, None] == Q_u[..., None]) & (P_first[:, None] <= Q_t[..., None] - lag) & P_ok[:, None] & Q_ok[..., None]
    near = ((S_ep[:, None] == Q_u[..., None]) & (S_t[:, None] < Q_t[..., None])
            & (S_t[:, None] >= Q_t[..., None] - self.recent) & S_ok[:, None])
    recent = torch.zeros((B, mQ, mU), device=dev).scatter_add_(2, S_u[:, None].expand(-1, mQ, -1), near.float()) > 0
    stored = (S_ep[:, None] == Q_u[..., None]) & (S_t[:, None] <= Q_t[..., None] - lag) & S_ok[:, None]   # [B, Q, E]
    last = torch.full((B, mQ, mU), -1, dtype=torch.long, device=dev).scatter_reduce(
        2, S_u[:, None].expand(-1, mQ, -1), torch.where(stored, S_t[:, None], -1), "amax")      # latest stored sighting
    supported[qb, ql] = (old & (P_xy[:, None] == Q_p[:, :, None]).all(-1)).any(-1)[qb, iq]
    hb, hq = old.any(-1).nonzero(as_tuple=True)
    if not len(hb) or not len(cells):
        return supported, None
    ends, nU = torch.stack([torch.bincount(hb, minlength=B).cumsum(0), nU]).tolist()
    found, w = [], len(cells)
    for b in range(B):
        q, U = hq[(ends[b - 1] if b else 0):ends[b]], nU[b]
        if not len(q):
            continue
        a, c = loc.sightings(loc.phase(Q_p[b, q])), loc.sightings(loc.phase(P_xy[b, :U]))
        n = max(1, 2 ** 24 // (a.shape[0] * a.shape[1] * c.shape[1]))
        val, src = zip(*[(a.flatten(0, 1) @ c[u:u + n].flatten(0, 1).T / loc.W.shape[0]).unflatten(0, a.shape[:2])
                         .unflatten(-1, (-1, c.shape[1])).max(-1) for u in range(0, len(c), n)])
        val, src = torch.cat(val, -1), torch.cat(src, -1)                # [Q, w, U]
        best = val.masked_fill(~old[b, q, :U][:, None], -math.inf).amax(-1)
        rival = val.masked_fill(~recent[b, q, :U][:, None], -math.inf).amax(-1)
        ok = (best.double() > self.null) & (best >= rival)               # which cells are aligned: unchanged
        cand = old[b, q, :U][:, None] & (val.double() > self.null) & ok[..., None]
        iqc, icl, iu_ = cand.nonzero(as_tuple=True)
        age = (Q_t[b, q][iqc] - last[b, q][iqc, iu_]).float()
        found.append((torch.stack([torch.full_like(iqc, b), Q_l[b, q][iqc], cells[icl], cells[src[iqc, icl, iu_]],
                                   P_first[b, iu_], P_xy[b, iu_, 0], P_xy[b, iu_, 1]], -1),
                      torch.stack([(val[iqc, icl, iu_].double() - self.null) / (1 - self.null), age.log().double()], -1)))
    if not found:
        return supported, None
    rows, feat = torch.cat([r for r, _ in found]), torch.cat([f for _, f in found]).float()
    if not len(rows):
        return supported, None
    key, group = torch.unique(rows[:, [0, 1, 4]], dim=0, return_inverse=True)       # (lane, time, donor's first time)
    at = torch.full((len(key),), len(rows), device=dev).scatter_reduce(0, group, torch.arange(len(rows), device=dev), "amin")
    lanes, counts = torch.unique_consecutive(key[:, 0], return_counts=True)
    ends = counts.cumsum(0).tolist()
    bounds = [(l, e - c, e) for l, c, e in zip(lanes.tolist(), counts.tolist(), ends)]
    skey, seg = torch.unique(rows[:, [0, 1, 2]], dim=0, return_inverse=True)        # (lane, time, dst)
    return supported, Candidates(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],
                                 loc.phase(rows[at, 5:7]), feat, seg, skey[:, 0], skey[:, 1], skey[:, 2])


def chunk(self, s, h, run):
    """PlaceMemory.chunk with the aligned cells read as the learned blend of their candidates."""
    st, P, L = run.state, run.prefix, run.uid.shape[1]
    js, dev, joined = L - P, h.device, lambda a, b: torch.cat([a, b[:, P:]], 1)
    eh = joined(st["pend_h"][:, s].to(h.dtype), h)
    efix, epos, eok, euid = (joined(st["pend_" + k], v) for k, v in
                             (("fix", run.fix), ("pos", run.pos), ("ok", run.valid), ("uid", run.uid)))
    with torch.autocast(dev.type, enabled=False):
        keys, q = self.feature(s, self.location.phase(epos)), self.feature(s, self.location.phase(run.pos))
    vals = self.value(s, eh, efix)
    with torch.autocast(dev.type, enabled=False):
        wts = self.weight(s, vals) * (1 if run.scale is None else joined(st["pend_scale"], run.scale))
        nxt = torch.arange(eh.shape[1], device=dev) + 1
        j = nxt.clamp(max=L - 1)
        wrote = eok & (nxt < L)[None] & run.valid[:, j] & (run.uid[:, j] == euid)
        m, run.snaps[s], f = self.solve(s, keys, vals, wts, wrote, euid, run.uid, run.valid,
                                        {"P": st["P"][:, s], "Wd": st["Wd"][:, s], "uid": st["uid"]}, q, js)
        m = m.unflatten(-1, (M.SLOTS, self.c))
        if run.aligned is not None:
            a = run.aligned
            m = m.clone()
            m[a.s_lane, a.s_time, a.s_dst] = blend(self, a, self.read(s, f, a))
    empty = (q @ self.stores[s].W2_0.T).unflatten(-1, (M.SLOTS, self.c))
    run.pend[s] = h[:, js - self.window:].detach().to(torch.bfloat16)
    return torch.where(run.unsupported[..., None], empty, m).flatten(-2)


@torch.no_grad()
def stream_read(self, pos, ts, uid, fix):
    """PlaceStream.read with the aligned cells read as the learned blend of their candidates."""
    mem = self.mem
    self.frame = pos, ts, uid
    leaving = self.pending.pop(0) if len(self.pending) > mem.window else None
    supported, aligned = mem.route(self.seen, uid, ts, pos, torch.ones_like(uid, dtype=torch.bool))
    unsupported = (~supported)[..., None] & torch.nn.functional.pad(mem.location.world, (0, 1))
    with torch.autocast(pos.device.type, enabled=False):
        self._sync_prior()
        reset = self.uid != uid[:, 0]
        if bool(reset.any()):
            self.P = torch.where(reset[:, None, None, None], self._initial_precision, self.P)
            self.W = torch.where(reset[:, None, None, None], self._prior, self.W)
        if leaving is not None:
            keys, values, weights_ = (torch.stack(column, 1).squeeze(2) for column in zip(*leaving[0]))
            valid = (leaving[1] == uid)[:, 0]
            pk = (self.P @ keys.double()[..., None]).squeeze(-1)
            scale = (weights_.double().reciprocal() + (keys.double() * pk).sum(-1)).rsqrt() * valid[:, None]
            hh = pk * scale[..., None]
            residual = (values - (self.W @ keys[..., None]).squeeze(-1)) * scale.float()[..., None]
            self.W = torch.baddbmm(self.W.flatten(0, 1), residual.flatten(0, 1)[:, :, None],
                                   hh.float().flatten(0, 1)[:, None, :]).reshape_as(self.W)
            self.P = torch.baddbmm(self.P.flatten(0, 1), hh.flatten(0, 1)[:, :, None],
                                   hh.flatten(0, 1)[:, None, :], alpha=-1).reshape_as(self.P)
        self.uid = uid[:, 0]
        phase = mem.location.phase(pos)[:, 0]
        query = torch.stack([mem.feature(s, phase) for s in range(len(mem.stores))], 1)
        reads = (self.W @ query[..., None]).squeeze(-1).transpose(0, 1).unflatten(-1, (M.SLOTS, mem.c))
        if aligned is not None:
            donor = torch.stack([mem.feature(s, aligned.g_phase) for s in range(len(mem.stores))])
            blocks = [torch.bmm(donor[:, lo:hi], self.W[lane].transpose(1, 2)) for lane, lo, hi in aligned.bounds]
            cells = torch.cat(blocks, 1).unflatten(-1, (M.SLOTS, mem.c))
            reads[:, aligned.s_lane, aligned.s_dst] = blend(mem, aligned, cells[:, aligned.group, aligned.src])
            unsupported[aligned.lane, aligned.time, aligned.dst] = False
    empty = torch.bmm(query.transpose(0, 1), self._prior.transpose(1, 2)).unflatten(-1, (M.SLOTS, mem.c))
    reads = torch.where(unsupported[:, 0][None, :, :, None], empty, reads)
    self.values = [value.flatten(-2)[:, None] for value in reads.unbind(0)]
    self.look(fix)
