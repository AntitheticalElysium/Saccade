"""The place memory's read, revised 11-26 (AGENT.md decision 6 point 5), its memory side: whole stored frames, fetched by
one learned frame score. The world's read of what is fetched (rotary location codes, the frame score added to the
logits, a null) is in world.py. The store, the writes and stage A's parts (the location code, the camera calibration,
the motion model, the view key) are 20261125_place_memory's, unchanged.

- relations: for each binned relation between two views (their code difference read back through the transition), which
  of the drawn view's world cells the earlier view shows, and which drawn cell each of its screen cells shows;
- FrameMemory.facts: every stored frame's frame-level facts for a drawn frame; FrameMemory.fetch: the score, the top
  frames (in training also frames sampled from the rest by score) and their content;
- ChunkMemory: the 16 training streams a chunk at a time. Every frame is written whatever is read, and codes are
  running sums of the sensed motion, so a chunk's frames are written first and all read at once, each from the frames
  before it (by index);
- run_lanes: episodes as lanes stepped together (the readings' path).
"""
import importlib, math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
LM, PR, S2, D, M = PL.LM, PL.PR, PL.S2, PL.D, PL.M
HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
DEV, MAP, NCELL, PH, KEY = PL.DEV, PL.MAP, PL.NCELL, PL.PH, PL.KEY
RD = CFG["read"]
WINDOW = RD["window"]
CONTENT = 16 + 64 + 1 + 9 + 8            # a stored cell: coarse token, fine token, fine present, crop position, lighting
NF = 30                                   # a stored frame's facts (FACTS)
FACTS = ["entering", "view", "beyond_window", "glimpse_view", "glimpse_entering", "view_key"] + [f"age{i}" for i in range(5)] \
    + [f"light{i}" for i in range(8)] + [f"light_latest{i}" for i in range(8)] + ["write_confidence", "uncertainty_now", "dreamed"]
assert len(FACTS) == NF
CONSTANT_IN_CLASSIC = [FACTS.index(k) for k in ("write_confidence", "uncertainty_now", "dreamed")]   # start at zero weight


def relations(parts):
    """Two views share a place where the drawn cell i and the stored screen cell c' satisfy
    dec(code_drawn - code_stored) = dec(psi[c'] - psi[i]) (both world cells, at the tolerance WIDTH). For each binned
    relation: mask [R, nW], the drawn view's world cells the stored view shows; cmap [R, NCELL], the drawn world cell
    (index into the world cells) each stored screen cell shows, -1 none. A lookup from the binned relation to its row.
    Recomputed when the code, the calibration or the tolerance changes (as place.tables)."""
    calib, code = parts["calib"], parts["code"]
    sig = (int(calib.world.sum()), code.psi._version, code.W._version, id(code), PL.WIDTH)
    cached = getattr(code, "_relations", None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    cells = torch.nonzero(calib.world.cpu())[:, 0]
    nW = len(cells)
    with torch.no_grad():
        ps = code.psi.detach()[cells.to(code.psi.device)].float()
        dd = code.dec((ps[None, :] - ps[:, None]).reshape(-1, PH)).cpu().view(nW, nW, 2)   # [i, c'] = dec(psi[c'] - psi[i])
    q = torch.round(dd / PL.WIDTH).long()
    uniq, inv = torch.unique(q.reshape(-1, 2), dim=0, return_inverse=True)
    inv = inv.view(nW, nW)
    lo = uniq.min(0).values
    span = uniq.max(0).values - lo + 1
    lut = torch.full((int(span[0]), int(span[1])), -1, dtype=torch.long)
    lut[uniq[:, 0] - lo[0], uniq[:, 1] - lo[1]] = torch.arange(len(uniq))
    mask = torch.zeros(len(uniq), nW, dtype=torch.bool)
    cmap = torch.full((len(uniq), NCELL), -1, dtype=torch.long)
    ii = torch.arange(nW)[:, None].expand(nW, nW)
    mask[inv, ii] = True
    cmap[inv, cells[None, :].expand(nW, nW)] = ii
    rel = {"cells": cells.to(DEV), "nW": nW, "lut": lut.to(DEV), "lo": lo.to(DEV), "span": span.to(DEV),
           "mask": mask.to(DEV), "cmap": cmap.to(DEV)}
    code._relations = (sig, rel)
    return rel


class FrameScore(nn.Module):
    """One score per stored frame for the frame being drawn, from its facts and the belief (no gradient into the belief).
    It starts as its prior, the share of the drawn view the frame shows that the previous frame doesn't, with a learned
    weight from 1; the MLP's output starts at zero, and inputs that never vary in Classic's training start at zero
    weight (their gradient is then zero while they don't vary)."""

    def __init__(self, belief_dim):
        super().__init__()
        h = RD["score_hidden"]
        self.facts = nn.Linear(NF, h)
        self.norm = nn.LayerNorm(belief_dim, elementwise_affine=False)
        self.belief = nn.Linear(belief_dim, h, bias=False)
        self.out = nn.Linear(h, 1)
        self.prior = nn.Parameter(torch.ones(()))
        with torch.no_grad():
            self.facts.weight[:, CONSTANT_IN_CLASSIC] = 0
            self.out.weight.zero_(); self.out.bias.zero_()

    def forward(self, f, belief):
        """f [..., K, NF], belief [..., Bd] -> [..., K]."""
        hb = self.belief(self.norm(belief.float().detach()))
        h = F.gelu(self.facts(f.float()) + hb[..., None, :])
        return self.prior * f[..., 0].float() + self.out(h)[..., 0]


class FrameMemory(PL.PlaceMemory):
    """20261125's store and moves, read by whole frames. partial: stored frames may hold only some cells (the dream
    overlay), so a frame's view is the cells it stored."""
    partial = False

    def facts(self, b, t, xq, Fm, unc_now=None, memcell=False):
        """For drawn frames t [Q] of lanes b [Q] at codes xq [Q, PH]: every stored frame f < t's facts [Q, Fm, NF] (FACTS)
        and validity [Q, Fm]. With memcell, also which drawn world cells are memory's job [Q, nW]: the place is shown by
        a stored frame older than the previous one and not by the previous frame (score_diag.kinds_of's 'memory')."""
        rel = relations(self.p)
        Q, nW, dev = len(b), rel["nW"], self.TH.device
        fr = torch.arange(Fm, device=dev)
        stored = self.wm[b, :Fm]                                         # [Q, Fm, NCELL]
        ok = (fr[None] < t[:, None]) & stored.any(-1)
        dx = self.dec(xq)[:, None] - self.dec(self.TH[b, :Fm])
        q = torch.round(dx / PL.WIDTH).long() - rel["lo"]
        inr = (q >= 0).all(-1) & (q < rel["span"]).all(-1)
        qc = torch.minimum(q.clamp(min=0), rel["span"] - 1)
        row = torch.where(inr & ok, rel["lut"][qc[..., 0], qc[..., 1]], -1)
        has = row >= 0
        rw = row.clamp(min=0)
        if self.partial:
            idx = rel["cmap"][rw]                                        # [Q, Fm, NCELL]
            v = (idx >= 0) & has[..., None] & stored
            cover = torch.zeros(Q, Fm, nW + 1, dtype=torch.uint8, device=dev).scatter_(-1, torch.where(v, idx, nW), 1)[..., :nW].bool()
        else:
            cover = rel["mask"][rw] & has[..., None]                    # [Q, Fm, nW]
        qi = torch.arange(Q, device=dev)
        tp = (t - 1).clamp(min=0)
        prev = cover[qi, tp.clamp(max=Fm - 1)] & (t > 0)[:, None]        # what the previous frame shows of the drawn view
        inwin = (fr[None] >= (t - WINDOW).clamp(min=0)[:, None]) & (fr[None] < t[:, None])
        win = (cover & inwin[..., None]).any(1)
        view = cover.float().mean(-1)
        enter = (cover & ~prev[:, None]).float().mean(-1)
        beyond = (cover & ~win[:, None]).float().mean(-1)
        gw = self.win[b, :Fm]                                            # [Q, Fm, 9] the glimpse's screen cells
        gl = rel["cmap"][rw[..., None], gw.clamp(min=0)]
        gin = (gl >= 0) & has[..., None] & (gw >= 0) & torch.gather(stored, 2, gw.clamp(min=0))
        gent = gin & ~torch.gather(prev, 1, gl.clamp(min=0).view(Q, -1)).view(Q, Fm, -1)
        vk = torch.einsum("qd,qfd->qf", self.vkey[b, tp], self.vkey[b, :Fm]) * (t > 0)[:, None]
        age = PR.age_features((t[:, None] - fr[None]).float(), ok)
        lf = self.light[b, :Fm]
        lp = (self.light[b, tp] * (t > 0)[:, None])[:, None].expand(-1, Fm, -1)
        wconf = 1 / (1 + self.unc[b, :Fm])
        un = (torch.zeros(Q, device=dev) if unc_now is None else unc_now)[:, None].expand(-1, Fm)
        f = torch.cat([enter[..., None], view[..., None], beyond[..., None], gin.float().mean(-1, keepdim=True),
                       gent.float().mean(-1, keepdim=True), vk[..., None], age, lf, lp, wconf[..., None], un[..., None],
                       self.dream[b, :Fm].float()[..., None]], -1)
        if memcell:
            early = cover & (fr[None, :, None] < (t - 1)[:, None, None])
            return f * ok[..., None], ok, early.any(1) & ~prev
        return f * ok[..., None], ok

    def content(self, b, frames, fok):
        """The fetched frames' world cells: content [Q, K, nW, CONTENT], code [Q, K, PH], which cells are present [Q, K, nW]."""
        rel = relations(self.p)
        cells = rel["cells"]
        bb = b[:, None]
        tok = self.tok[bb, frames][:, :, cells].float()
        win = self.win[bb, frames]
        hit = win[..., None, :] == cells[None, None, :, None]            # [Q, K, nW, 9]
        fpres = hit.any(-1)
        j = hit.float().argmax(-1)
        g = self.g[bb, frames].float()                                   # [Q, K, 9, 64]
        fine = torch.gather(g, 2, j[..., None].expand(-1, -1, -1, 64)) * fpres[..., None]
        crop = F.one_hot(j, 9).float() * fpres[..., None]
        light = self.light[bb, frames][:, :, None].expand(-1, -1, len(cells), -1)
        kok = self.wm[bb, frames][:, :, cells] & fok[..., None]
        c = torch.cat([tok, fine, fpres[..., None].float(), crop, light], -1) * kok[..., None]
        return c, self.TH[bb, frames], kok

    @torch.no_grad()
    def fetch(self, score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        """The read's input for drawn frames t [Q] of lanes b at codes xq: every stored frame scored (no gradient), the
        top k (exact ties: the newer first), and in training `explore` more sampled from the rest by score (Gumbel top-k
        on the score). Returns the pin rows {content, fth, facts, kok, xq, belief, frames, fok} [Q, ...]."""
        Fm = max(int(t.max()), 1)
        f_, ok, mc = self.facts(b, t, xq, Fm, unc_now, memcell=True)
        # A separately trained selector owns the fetch only. The caller's
        # score is still the denoiser's within-read weighting and null gate.
        selector = self.p.get("selector", score)
        s = selector(f_, belief).masked_fill(~ok, -float("inf"))
        sv, si = s.flip(-1).sort(dim=-1, descending=True, stable=True)
        si = Fm - 1 - si
        K = k + explore
        if Fm < K:                                                       # fewer stored frames than slots: pad
            pad = K - Fm
            sv = torch.cat([sv, torch.full((len(b), pad), -float("inf"), device=sv.device)], -1)
            si = torch.cat([si, torch.zeros(len(b), pad, dtype=si.dtype, device=si.device)], -1)
        frames, fok = si[:, :k], torch.isfinite(sv[:, :k])
        if explore:
            rs, ri = sv[:, k:], si[:, k:]
            u = torch.rand(rs.shape, device=rs.device, generator=gen).clamp(1e-12, 1 - 1e-12)
            j = (rs - torch.log(-torch.log(u))).topk(explore, -1).indices
            frames = torch.cat([frames, torch.gather(ri, 1, j)], -1)
            fok = torch.cat([fok, torch.isfinite(torch.gather(rs, 1, j))], -1)
        frames = torch.where(fok, frames, torch.zeros_like(frames))
        facts = torch.gather(f_, 1, frames[..., None].expand(-1, -1, NF)) * fok[..., None]
        c, fth, kok = self.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}


def empty_pin(shape, K, nW, Bd, dev=DEV):
    """An all-absent read input (only the null is read) of leading shape `shape`."""
    z = lambda *s, dt=torch.float32: torch.zeros(*shape, *s, device=dev, dtype=dt)
    return {"content": z(K, nW, CONTENT, dt=torch.float16), "fth": z(K, PH), "facts": z(K, NF), "kok": z(K, nW, dt=torch.bool),
            "xq": z(PH), "belief": z(Bd, dt=torch.float16), "frames": z(K, dt=torch.long), "fok": z(K, dt=torch.bool),
            "memcell": z(nW, dt=torch.bool)}


class ChunkMemory:
    """The 16 training streams as lanes of one FrameMemory, a chunk at a time. A lane resets at its episode's start (as
    20261125's StreamBatch, whose lane walk this keeps, double reset after an episode switch in the prefix included:
    those prefix frames only serve as context for frames of their own episode, none of which train in the chunk); the
    next chunk's prefix frames reuse what was computed. The running calibration's counts accumulate on the GPU."""

    def __init__(self, parts, n, eps, spos, start, Bd):
        self.parts, self.eps, self.spos, self.start, self.Bd = parts, eps, spos, start, Bd
        self.C = max(e.T for e in eps) + 1
        self.mem = FrameMemory(parts, n, self.C)
        self.n = n; self.ep = [-1] * n; self.last = [-1] * n
        self.K = RD["frames_in_training"]
        self.cache = empty_pin((n, 16), self.K, relations(parts)["nW"], Bd)
        self.cache_m = torch.zeros(n, 16, 2, device=DEV)
        self.cache_t = torch.full((n, 16), -1, dtype=torch.long)
        self.cS, self.cN = {}, {}
        self.steps = 0

    def flush_calibration(self, calib):
        for k, v in self.cS.items():
            calib.S[k] = calib.S.get(k, 0) + v.double().cpu(); calib.N[k] = calib.N.get(k, 0) + self.cN[k]
        self.cS, self.cN = {}, {}

    def feats(self, chunk, Pc, belief, score, gen, k=None, explore=None):
        """The read's input [n, L, ...] and the committed motion [n, L, 2] for every frame of the chunk. belief [n, L, Bd]:
        the denoiser's memory tokens of each frame (beliefs())."""
        k = RD["frames"] if k is None else k
        explore = self.K - k if explore is None else explore
        ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
        n, L = ei.shape
        rel = relations(self.parts)
        pin = empty_pin((n, L), k + explore, rel["nW"], self.Bd)
        mo = torch.zeros(n, L, 2, device=DEV)
        segs, cached = [[] for _ in range(n)], []
        for b in range(n):                                               # the lane walk (host)
            cur = None
            for j in range(L):
                if not valid[b, j] or ei[b, j] < 0:
                    continue
                e, t = int(ei[b, j]), int(ts[b, j])
                if e != self.ep[b] or (t == 0 and self.last[b] >= 0):
                    cur = {"reset": True, "frames": []}; segs[b].append(cur)
                    self.ep[b], self.last[b] = e, -1; self.cache_t[b] = -1
                if t <= self.last[b]:
                    assert int(self.cache_t[b, t % 16]) == t
                    cached.append((b, j, t % 16)); continue
                if cur is None:
                    cur = {"reset": False, "frames": []}; segs[b].append(cur)
                assert not cur["frames"] or cur["frames"][-1][1] == t - 1
                cur["frames"].append((j, t)); self.last[b] = t
        if cached:                                                       # the prefix, from the cache (before it is overwritten)
            cb, cj, cs = (torch.tensor(x, device=DEV) for x in zip(*cached))
            for key in pin:
                pin[key][cb, cj] = self.cache[key][cb, cs]
            mo[cb, cj] = self.cache_m[cb, cs]
        P, V, G = Pc.p.float(), Pc.v.float(), Pc.g.float()
        fixs = torch.as_tensor(chunk["fixation"], device=DEV)
        tab = PL.tables(self.parts)
        for s in range(max((len(x) for x in segs), default=0)):
            lanes = [b for b in range(n) if len(segs[b]) > s]
            self.mem.reset([b for b in lanes if segs[b][s]["reset"]])
            rows = [(b, j, t) for b in lanes for (j, t) in segs[b][s]["frames"]]
            if not rows:
                continue
            rb, rj, rt = (torch.tensor(x, device=DEV) for x in zip(*rows))
            dh = np.zeros((len(rows), 2), np.float32)
            for i, (b, j, t) in enumerate(rows):
                if t > 0:
                    e = int(ei[b, j])
                    dh[i] = self.spos[self.start[e] + t] - self.spos[self.start[e] + t - 1]
            d = torch.as_tensor(dh, device=DEV)
            # move: running sums of the sensed motion's steps per lane, from the lane's path (zero at an episode start)
            stp = self.mem.step_code(d) * (rt > 0)[:, None]
            cs = torch.cumsum(stp, 0)
            first = torch.ones(len(rows), dtype=torch.bool, device=DEV); first[1:] = rb[1:] != rb[:-1]
            g0 = torch.cumsum(first.long(), 0) - 1                        # group of each row
            starts = torch.nonzero(first)[:, 0]
            before = cs[(starts - 1).clamp(min=0)] * (starts > 0)[:, None]  # the running sum before each lane's rows
            base = torch.where((rt[starts] == 0)[:, None], torch.zeros_like(self.mem.path[rb[starts]]), self.mem.path[rb[starts]])
            x = base[g0] + cs - before[g0]
            last = torch.cat([starts[1:] - 1, torch.tensor([len(rows) - 1], device=DEV)])
            self.mem.path[rb[last]] = x[last]
            self.mem.var[rb[last]] = 0
            # remember: every frame of the segment
            m = self.mem
            m.TH[rb, rt] = x; m.unc[rb, rt] = 0; m.wm[rb, rt] = tab["world"][None].expand(len(rows), -1)
            pr, vr = P[rb, rj], V[rb, rj]
            m.vkey[rb, rt] = self.parts["key"](pr[:, tab["cells"]], vr)
            m.tok[rb, rt] = pr.half(); m.light[rb, rt] = vr; m.g[rb, rt] = G[rb, rj].half()
            m.win[rb, rt] = M.window(fixs[rb, rj]); m.dream[rb, rt] = False
            m.n.scatter_reduce_(0, rb, rt + 1, reduce="amax")
            mvd = (rt > 0) & (d.abs().sum(-1) > 0)                       # the running calibration's counts
            if bool(mvd.any()):
                iv = torch.nonzero(mvd)[:, 0]
                cd = torch.cdist(m.tok[rb[iv], rt[iv] - 1].float(), pr[iv], p=1)
                keys = [(round(float(dh[i][0]), 2), round(float(dh[i][1]), 2)) for i in iv.tolist()]
                for key in set(keys):
                    idx = [a for a, kk in enumerate(keys) if kk == key]
                    self.cS[key] = self.cS.get(key, 0) + cd[idx].sum(0); self.cN[key] = self.cN.get(key, 0) + len(idx)
            # recall: every frame of the segment from the frames before it
            tq = CFG["engineering"]["score_tile_queries"]
            for a in range(0, len(rows), tq):
                sl = slice(a, a + tq)
                out = m.fetch(score, rb[sl], rt[sl], x[sl], belief[rb[sl], rj[sl]], k, explore, gen)
                for key in pin:
                    pin[key][rb[sl], rj[sl]] = out[key].to(pin[key].dtype)
            mo[rb, rj] = d
            slot = rt % 16
            for key in pin:
                self.cache[key][rb, slot] = pin[key][rb, rj]
            self.cache_m[rb, slot] = d
            self.cache_t[rb.cpu(), slot.cpu()] = rt.cpu()
            self.steps += len(rows)
        return pin, mo


def run_lanes(parts, eps, hook=None, post_hook=None, mem_cls=FrameMemory):
    """place.run_lanes with a FrameMemory (the readings' path): episodes as lanes, stepped together, the sense always
    present. hook(mem, t, x, active) before each write; post_hook(mem, t, active) after."""
    B = len(eps); T = [len(e["p"]) - 1 for e in eps]; C = max(T) + 1
    mem = mem_cls(parts, B, C)
    pad = lambda k, shape, dt: torch.stack([torch.cat([torch.as_tensor(e[k]).to(DEV).to(dt), torch.zeros((C - len(e[k]),) + shape, device=DEV, dtype=dt)]) for e in eps])
    P = pad("p", (NCELL, 16), torch.float32); V = pad("v", (8,), torch.float32); G = pad("g", (9, 64), torch.float32)
    FX = pad("fix", (2,), torch.long); A = pad("prev_action", (), torch.long)
    pos = torch.stack([torch.cat([torch.as_tensor(e["pos"], dtype=torch.float32), torch.zeros(C - len(e["pos"]), 2)]) for e in eps]).to(DEV)
    d = torch.cat([torch.zeros(B, 1, 2, device=DEV), pos[:, 1:] - pos[:, :-1]], 1)
    xpre = torch.zeros(B, C, PH, device=DEV)
    Tt = torch.tensor(T, device=DEV)
    with torch.no_grad():
        for t in range(C):
            tt = torch.full((B,), t, device=DEV, dtype=torch.long)
            active = tt <= Tt
            mem.frame = t
            x, var = mem.predict(tt, A[:, t], d[:, t], None, active=active)
            xpre[:, t] = x
            if hook is not None:
                hook(mem, tt, x, active)
            mem.write(tt, P[:, t], V[:, t], G[:, t], FX[:, t], x, var, active)
            if post_hook is not None:
                post_hook(mem, tt, active)
    return mem, xpre
