"""The location stage's estimator and the world's read, batched over lanes (streams in training, episodes in stage
A and the readings) on the GPU. Recognition is propose then verify (location.candidates, align, decide; amended 11-24):
the whole-view key proposes candidate views, every alignment of each with the current view is scored by the bounded
cell code, and an accepted match moves the code by its precision relative to the path-integrated estimate's. Exact
ties are broken toward the newer entry. profile() times it against P1's budget.

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.batch profile
"""
import importlib, json, math, sys, time

import numpy as np
import torch
import torch.nn.functional as F

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
LM, M = LOC.LM, LOC.LM.M
DEV, NCELL, WIDTH, EXCL, ACC = LOC.DEV, LOC.NCELL, LOC.WIDTH, LOC.EXCL, LOC.ACC
MAP = LM.MAP
KC_, NEAR, PER_PLACE = 25, 100, 5
FEAT = 5 + 16 + 1 + 8 + 64 + 1 + 9 + 2 + 1 + 1 + 1      # age, token, write conf, light, fine, flag, crop, rel d, sim, unc, dream
REL = slice(104, 106)                                   # the relative displacement (the read expands it to phases)


CH = 512                                                # frames per chunk of the similarity searches (memory-bounded)


def chunked_topk(score, Fm, k, largest):
    """Top k over all entries of frames [0, Fm), computed chunk by chunk with a running merge. score(a, b) -> values
    [B, Q, (b - a) * 81] for frames [a, b). Returns values and global entry indices (frame * 81 + cell)."""
    bv = bi = None
    for a in range(0, Fm, CH):
        b = min(Fm, a + CH)
        v = score(a, b)
        kk = min(k, v.shape[-1])
        cv, ci = v.topk(kk, dim=-1, largest=largest)
        ci = ci + a * NCELL
        if bv is None:
            bv, bi = cv, ci
        else:
            mv, mi = torch.cat([bv, cv], -1), torch.cat([bi, ci], -1)
            kk = min(k, mv.shape[-1])
            bv, j = mv.topk(kk, dim=-1, largest=largest)
            bi = torch.gather(mi, -1, j)
    return bv, bi


class BatchMemory:
    """B lanes, capacity C frames each. mode: 'full' (correction and repair), 'current' (correction of the current
    frame only) or 'none' (no recognition). gate False: proposals are logged, never applied. ref: also score Codex's
    frozen-token reference (stage A's gates). Every frame writes its world cells, each with the offset it was written
    with, its view key and its cells' verifier codes."""

    def __init__(self, parts, B, C, mode="full", gate=True, ref=False):
        self.p, self.B, self.C, self.mode, self.use_gate, self.ref = parts, B, C, mode, gate, ref
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=DEV, dtype=dt)
        self.X, self.var, self.R = z(B, C, 2), z(B, C), z(B, C, 2)       # R: repairs added to earlier frames
        self.trail = z(B, C, dt=torch.long)
        self.vkey = z(B, C, 32); self.ucode = z(B, C, NCELL, LOC.EMB, dt=torch.float16)
        self.rawkey = z(B, C, 16) if ref else None
        self.off = z(B, C, NCELL, 2); self.wm = z(B, C, NCELL, dt=torch.bool)
        self.anch = z(B, C, dt=torch.bool)                               # the view is anchored: connected to the map
        self.tok = z(B, C, NCELL, 16, dt=torch.float16); self.light = z(B, C, 8)
        self.g = z(B, C, 9, 64, dt=torch.float16); self.win = torch.full((B, C, 9), -1, dtype=torch.long, device=DEV)
        self.unc = z(B, C); self.dream = z(B, C, dt=torch.bool)
        self.anchor = z(B, dt=torch.long); self.var_since = z(B); self.cur = z(B, dt=torch.long)
        self.lost = z(B, dt=torch.bool); self.n_trails = torch.ones(B, dtype=torch.long, device=DEV)
        self.rec_t = torch.full((B, ACC), -10 ** 9, dtype=torch.long, device=DEV); self.rec_d = z(B, ACC, 2)
        self.n = z(B, dt=torch.long)                                     # frames written
        self.frames = torch.arange(C, device=DEV)
        self._applied = torch.zeros((), dtype=torch.long, device=DEV); self._proposals = torch.zeros((), dtype=torch.long, device=DEV)
        self.log = [[] for _ in range(B)]                                # per lane: (t, feats, delta, accept, ok, gain)
        self.keep_log = False
        self.last = None                                                 # the last step's alignments (ref: diagnostics)

    def reset(self, lanes):
        if not len(lanes):
            return
        for a in (self.X, self.var, self.R, self.vkey, self.ucode, self.off, self.light, self.unc):
            a[lanes] = 0
        if self.rawkey is not None:
            self.rawkey[lanes] = 0
        for a in (self.trail, self.wm, self.anch, self.dream, self.anchor, self.cur, self.lost, self.n):
            a[lanes] = 0
        self.tok[lanes] = 0; self.g[lanes] = 0; self.win[lanes] = -1
        self.var_since[lanes] = 0; self.n_trails[lanes] = 1; self.rec_t[lanes] = -10 ** 9; self.rec_d[lanes] = 0
        for b in lanes.tolist():
            self.log[b] = []

    # ------------------------------------------------------------------ before the frame

    def predict(self, t, a, d, sensed):
        """t [B] frame index (> 0), a [B] command, d [B, 2] sensed displacement, sensed [B] bool -> x [B, 2], var [B]."""
        bi = torch.arange(self.B, device=DEV)
        prev = self.X[bi, (t - 1).clamp(min=0)]
        mode, var = self.p["motion"].mode(self.tok[bi, (t - 1).clamp(min=0)].float(), self.light[bi, (t - 1).clamp(min=0)], a)
        x = prev + torch.where(sensed[:, None], d, mode)
        v = torch.where(sensed, torch.full_like(var, LOC.SENSED_VAR), var)
        return torch.where((t == 0)[:, None], torch.zeros_like(x), x), torch.where(t == 0, torch.full_like(v, LOC.SENSED_VAR), v)

    def read(self, t, xq, X=None, extra=None):
        """The read's candidates for frame t [B] at places xq [B, 2] + each map cell's offset: the current trail's
        entries written before t, the nearest 100 (exact ties: newer first), ranked by code similarity, at most 5 per
        place newest first, 25. Returns the features [B, 63, 25, FEAT] and each cell's best candidate (frame, cell, ok)."""
        X = self.X if X is None else X
        calib, code = self.p["calib"], self.p["code"]
        off = calib.offset.to(DEV)[:MAP]; world = calib.world.to(DEV)[:MAP]
        Fm = int(t.max())
        out = torch.zeros(self.B, MAP, KC_, FEAT, device=DEV)
        if Fm == 0:
            return out, None
        q = xq[:, None] + off[None]                                                          # [B, 63, 2]

        def score(a, b):
            valid = self.wm[:, a:b] & (self.trail[:, a:b, None] == self.cur[:, None, None]) & (self.frames[None, a:b, None] < t[:, None, None])
            Pe = (X[:, a:b, None] + self.off[:, a:b]).reshape(self.B, -1, 2)
            fr_all = self.frames[a:b, None].expand(b - a, NCELL).reshape(-1)
            dist = (Pe[:, None] - q[:, :, None]).abs().max(-1).values + 1e-4 * (1 - fr_all.float() / self.C)
            return dist.masked_fill(~valid.reshape(self.B, -1)[:, None], float("inf"))
        dn, near = chunked_topk(score, Fm, NEAR, largest=False)
        k1 = dn.shape[-1]
        okn = torch.isfinite(dn)
        fr, ce = near // NCELL, near % NCELL
        bi0 = torch.arange(self.B, device=DEV)[:, None, None]
        P_c = X[bi0, fr] + self.off[bi0, fr, ce]
        sim = code.sim(q[:, :, None], P_c)
        b_ = torch.round(P_c / WIDTH).long(); bk = b_[..., 0] * 100003 + b_[..., 1]
        rank = ((bk[..., :, None] == bk[..., None, :]) & (fr[..., None, :] > fr[..., :, None]) & okn[..., None, :]).sum(-1)
        score = torch.where((rank < PER_PLACE) & okn, sim + 1e-7 * fr.float(), torch.full_like(sim, -1e9))
        k2 = min(KC_, k1)
        sc, sel = score.topk(k2, dim=-1)
        ok = (sc > -1e8) & world[None, :, None]
        g2 = lambda a: torch.gather(a, 2, sel)
        f_, c_, s_ = g2(fr), g2(ce), g2(sim)
        P_s = torch.gather(P_c, 2, sel[..., None].expand(-1, -1, -1, 2))
        bi = torch.arange(self.B, device=DEV)[:, None, None]
        age = (t[:, None, None] - f_).float()
        agef = LM.PR.age_features(age, ok)
        tok = self.tok[bi, f_, c_].float()
        wconf = (1 / (1 + self.unc[bi, f_]))[..., None]
        light = self.light[bi, f_]
        w9 = self.win[bi, f_]
        hitj = w9 == c_[..., None]
        fpres = hitj.any(-1) & ok
        j = hitj.float().argmax(-1)
        fine = self.g[bi, f_, j].float() * fpres[..., None]
        crop = F.one_hot(j, 9).float() * fpres[..., None]
        reld = P_s - q[:, :, None]
        unc = self.unc[torch.arange(self.B, device=DEV), (t - 1).clamp(min=0)][:, None, None, None].expand(-1, MAP, k2, 1)
        dre = self.dream[bi, f_].float()[..., None]
        f = torch.cat([agef, tok, wconf, light, fine, fpres[..., None].float(), crop, reld, s_[..., None], unc, dre], -1)
        out[:, :, :k2] = f * ok[..., None]
        return out, (f_[..., 0], c_[..., 0], ok[..., 0])

    # ------------------------------------------------------------------ the frame

    @property
    def applied(self):
        return int(self._applied)

    @property
    def proposals(self):
        return int(self._proposals)

    def put(self, arr, t, val, act):
        """arr[lane, t[lane]] = val for the lanes in act, without a host sync (inactive lanes keep their value)."""
        bi = torch.arange(self.B, device=DEV)
        arr[bi, t] = torch.where(act.view(-1, *([1] * (val.dim() - 1))), val.to(arr.dtype), arr[bi, t])

    def step(self, t, p, v, g, fix, x, var, sensed_now, active):
        """Frame t [B] observed (lanes in `active`): place it at x, recognise, maybe correct (and repair), write."""
        B = self.B
        act = active
        self.put(self.X, t, x, act); self.put(self.var, t, var, act)
        self.var_since = torch.where(act, self.var_since + var, self.var_since)
        newly = act & ~self.lost & (self.var_since > WIDTH ** 2)
        self.lost |= newly
        self.cur = torch.where(newly, self.n_trails, self.cur); self.n_trails = self.n_trails + newly.long()
        self.put(self.trail, t, self.cur, act)
        if self.mode != "none":
            pr = self.propose(t, p, v, act & (t > 0))
            if pr is not None:
                has, delta, f, trl, bf, bd = pr
                f[:, LOC.F_SENSED] = sensed_now.float()
                big = delta.abs().max(-1).values > WIDTH
                upd = has & big
                old = self.rec_t < (t - ACC + 1)[:, None]
                self.rec_t = torch.where(upd[:, None] & old, torch.full_like(self.rec_t, -10 ** 9), self.rec_t)
                slot = F.one_hot(t % ACC, ACC).bool() & upd[:, None]
                self.rec_t = torch.where(slot, t[:, None], self.rec_t); self.rec_d = torch.where(slot[..., None], delta[:, None], self.rec_d)
                live = self.rec_t >= (t - ACC + 1)[:, None]
                cons_big = (live & ((self.rec_d - delta[:, None]).abs().max(-1).values < WIDTH)).sum(-1)
                cons = torch.where(big, cons_big, torch.full_like(cons_big, ACC))
                f[:, LOC.F_CONS] = torch.where(big, cons.float() / ACC, torch.ones_like(f[:, LOC.F_CONS]))
                acc = self.p["gate"](f, v) if self.use_gate else torch.zeros(B, device=DEV)
                gain = self.var_since / (self.var_since + LOC.VAR_MATCH)       # the match's precision against the path's
                theta = self.p.get("theta", 0.5)
                ok = has & (cons >= ACC) & (acc > (2.0 if theta is None else theta)) & (delta.abs().max(-1).values > 1e-3) & self.use_gate
                self._proposals += has.sum()
                if self.keep_log:
                    hl = torch.nonzero(has)[:, 0]
                    tc, fc, dc, ac, oc, gc, bc, ddc = (z[hl].cpu() for z in (t, f, delta, acc, ok, gain, bf, bd))
                    for j, b in enumerate(hl.tolist()):
                        self.log[b].append((int(tc[j]), fc[j], dc[j], float(ac[j]), bool(oc[j]), float(gc[j]), int(bc[j]), ddc[j]))
                if self.use_gate:                                        # what the correction leaves: the fused variance plus
                    left = gain * LOC.VAR_MATCH + ((1 - gain) ** 2) * (delta ** 2).sum(-1)   # the unapplied part, squared
                    self.apply(t, gain[:, None] * delta, trl, ok, left)
        tab = LOC.pair_tables(self.p["calib"])
        cells = tab["cells"]
        self.put(self.vkey, t, self.p["key"](p[:, cells], v), act)
        self.put(self.ucode, t, self.p["cell"](p, v), act)
        if self.rawkey is not None:
            self.put(self.rawkey, t, p[:, cells].float().mean(1), act)
        self.put(self.off, t, tab["offset"].expand(B, -1, -1), act); self.put(self.wm, t, tab["world"].expand(B, -1), act)
        self.put(self.anch, t, self.var_since <= LOC.VAR_MATCH, act)    # provisional since unsensed motion, until reconnected
        self.put(self.tok, t, p, act); self.put(self.light, t, v, act); self.put(self.g, t, g, act)
        self.put(self.win, t, M.window(fix), act); self.put(self.unc, t, self.var_since.sqrt(), act)
        self.n = torch.where(act, torch.maximum(self.n, t + 1), self.n)

    def propose(self, t, p, v, act):
        """Recognition for the lanes in act with t - EXCL > 0, against anchored views only (connected to the map; the
        filter comes before the shortlist): the whole-view key proposes candidate views (distinct places, plus the
        anchored views stored nearest the current estimate), every alignment of each with the current view is scored by
        the bounded cell code, and the verifier answers (location.decide). Returns has, Δ, the gate's features, the best
        candidate's trail, its frame and its alignment's displacement."""
        self.last = None
        Fn = t - EXCL
        act = act & (Fn > 0)
        Fm = int(Fn.max())                                               # the one host sync of the step
        tab = LOC.pair_tables(self.p["calib"])
        cells = tab["cells"]
        if Fm <= 0 or not len(cells):
            return None
        B, bi = self.B, torch.arange(self.B, device=DEV)
        valid = (self.frames[None, :Fm] < Fn[:, None]) & self.wm[:, :Fm].any(-1) & self.anch[:, :Fm] & act[:, None]   # anchors only
        x_now = self.X[bi, t]
        tq = p[:, cells]
        kq = self.p["key"](tq, v)
        cand, cv = LOC.candidates(torch.einsum("bd,bfd->bf", kq, self.vkey[:, :Fm]), self.X[:, :Fm], valid, x_now)
        Xc = self.X[bi[:, None], cand]
        wmc = self.wm[bi[:, None], cand][:, :, cells]
        uq = self.p["cell"](tq, v)
        uc = self.ucode[bi[:, None], cand][:, :, cells].float()
        z = self.p["cell"].evidence(torch.einsum("bce,bkde->bkcd", uq, uc))
        xh, score, ovl = LOC.align(tab, z, wmc, Xc, cv)
        has, xb, best, f = LOC.decide(self.p["cell"].nu, xh, score, ovl, x_now, self.var_since, self.lost)
        has = has & act
        if self.ref:
            fr = cand[:, :, None].expand(-1, -1, len(tab["NP"])).flatten(1)
            self.last = {"learned": (xh.flatten(1, 2), ovl.flatten(1), xb, has, score.flatten(1), fr, f,
                                     Xc[:, :, None].expand(-1, -1, len(tab["NP"]), -1).flatten(1, 2)),
                         "ref": self.reference(tab, tq, x_now, valid, Fm, act)}
        bf = cand[bi, best // len(tab["NP"])]
        return has, xb - x_now, f, self.trail[bi, bf], bf, tab["dvec"][best % len(tab["NP"])]

    def reference(self, tab, tq, x_now, valid, Fm, act):
        """Codex's frozen-token reference (diagnostic only): the shortlist by mean raw token (L1), and alignments scored
        by the mean L1 between raw tokens over the shared cells, with at least 16 shared."""
        B, bi, cells = self.B, torch.arange(self.B, device=DEV), tab["cells"]
        d = (self.rawkey[:, :Fm] - tq.float().mean(1)[:, None]).abs().mean(-1)
        cand, cv = LOC.candidates(-d, self.X[:, :Fm], valid, x_now)
        K, nW = cand.shape[1], len(cells)
        Xc = self.X[bi[:, None], cand]
        wmc = self.wm[bi[:, None], cand][:, :, cells]
        tc = self.tok[bi[:, None], cand][:, :, cells].float()
        l1 = torch.cdist(tq.float()[:, None].expand(B, K, nW, 16).reshape(B * K, nW, 16), tc.reshape(B * K, nW, 16), p=1).view(B, K, nW, nW)
        xh, score, ovl = LOC.align(tab, -l1, wmc, Xc, cv)
        hv = (ovl >= 16).flatten(1)
        m = (score / ovl.clamp(min=1)).flatten(1).masked_fill(~hv, -float("inf"))
        xf = xh.flatten(1, 2)
        return xf, ovl.flatten(1), xf[bi, m.argmax(-1)], hv.any(-1) & act

    def apply(self, t, c, trail, ok, left=None):
        """Corrections c [B, 2] at frames t for the lanes in ok: the current frame; with repair, the frames since the
        anchor by their share of the cumulative step variance (both ends fixed). Repaired views move, for the read, but
        don't become anchors: repair interpolates dead reckoning, it doesn't verify it. The uncertainty left is `left`
        (the fused variance plus the unapplied part of the correction, squared), so the current view anchors only once
        the applied pose agrees with the verified alignment (Codex)."""
        bi = torch.arange(self.B, device=DEV)
        if self.mode == "full":
            rng = (self.frames[None] > self.anchor[:, None]) & (self.frames[None] <= t[:, None])
            cs = torch.cumsum(self.var * rng, 1)
            tot = cs[bi, t].clamp(min=1e-12)
            share = cs / tot[:, None]
            rep_ = (rng & (self.frames[None] < t[:, None]) & (ok & (t - self.anchor > 1))[:, None]).float()
            add = rep_[..., None] * share[..., None] * c[:, None]
            self.X += add; self.R += add
        self.X[bi, t] = self.X[bi, t] + c * ok[:, None]
        join = ok & (self.lost | (self.cur != trail))
        self.trail = torch.where(join[:, None] & (self.trail == self.cur[:, None]), trail[:, None], self.trail)
        self.cur = torch.where(join, trail, self.cur)
        self.anchor = torch.where(ok, t, self.anchor)
        self.var_since = torch.where(ok, torch.zeros_like(self.var_since) if left is None else left, self.var_since)
        self.lost = self.lost & ~ok
        self.rec_t = torch.where(ok[:, None], torch.full_like(self.rec_t, -10 ** 9), self.rec_t)
        self._applied += ok.sum()


def run_lanes(parts, eps, mode="full", masks=None, hook=None, keep_log=False, post_hook=None, gate=True, ref=False):
    """Episodes as lanes, stepped together. eps: dicts with p, v, g, fix, prev_action [T + 1, ...] and pos (motion
    sensor). masks: per episode, True where the sense is withheld. hook(mem, t, x, active): called before each step
    (the reading's features). Returns the memory and per lane x before correction."""
    B = len(eps); T = [len(e["p"]) - 1 for e in eps]; C = max(T) + 1
    mem = BatchMemory(parts, B, C, mode, gate, ref); mem.keep_log = keep_log
    pad = lambda k, shape, dt: torch.stack([torch.cat([torch.as_tensor(e[k]).to(DEV).to(dt), torch.zeros((C - len(e[k]),) + shape, device=DEV, dtype=dt)]) for e in eps])
    P = pad("p", (NCELL, 16), torch.float32); V = pad("v", (8,), torch.float32); G = pad("g", (9, 64), torch.float32)
    FX = pad("fix", (2,), torch.long); A = pad("prev_action", (), torch.long)
    pos = torch.stack([torch.cat([torch.as_tensor(e["pos"], dtype=torch.float32), torch.zeros(C - len(e["pos"]), 2)]) for e in eps]).to(DEV)
    d = torch.cat([torch.zeros(B, 1, 2, device=DEV), pos[:, 1:] - pos[:, :-1]], 1)
    W = torch.zeros(B, C, dtype=torch.bool, device=DEV)
    if masks is not None:
        for b, m in enumerate(masks):
            if m is not None:
                W[b, :len(m)] = torch.as_tensor(m, device=DEV)
    xpre = torch.zeros(B, C, 2, device=DEV)
    Tt = torch.tensor(T, device=DEV)
    with torch.no_grad():
        for t in range(C):
            tt = torch.full((B,), t, device=DEV, dtype=torch.long)
            active = tt <= Tt
            sensed = ~W[:, t]
            if t == 0:
                x, var = torch.zeros(B, 2, device=DEV), torch.full((B,), LOC.SENSED_VAR, device=DEV)
            else:
                x, var = mem.predict(tt, A[:, t], d[:, t], sensed)
            xpre[:, t] = x
            if hook is not None:
                hook(mem, tt, x, active)
            mem.step(tt, P[:, t], V[:, t], G[:, t], FX[:, t], x, var, sensed, active)
            if post_hook is not None:
                post_hook(mem, tt, active)
    return mem, xpre


def profile(n=16, frames=400):
    """Seconds per batched step of the memory (prediction, recognition, writes; not the read) for n lanes of panel
    episodes with the training outages, against P1's budget for the component: 0.28 ms per frame-stream."""
    parts = LOC.load()
    eps = []
    for r in torch.load(LM.DATA / "tokens_panel.pt")[:n]:
        T = min(r["T"], frames)
        eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    rng = np.random.default_rng(7)
    masks = [LOC.outage_mask(e["T"], rng) for e in eps]
    run_lanes(parts, eps[:2], "full", masks[:2])                         # warm-up
    torch.cuda.synchronize(); t0 = time.time()
    mem, _ = run_lanes(parts, eps, "full", masks)
    torch.cuda.synchronize(); dt = time.time() - t0
    steps = max(e["T"] for e in eps) + 1
    res = {"lanes": n, "steps": steps, "sec_per_batched_step": dt / steps, "ms_per_frame_stream": 1000 * dt / steps / n,
           "budget_ms_per_frame_stream": 0.28, "corrections_applied": mem.applied, "proposals": mem.proposals}
    print(json.dumps(res, indent=1))
    (LOC.HERE / "profile_gpu.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"profile": lambda: profile()}[sys.argv[1]]()
