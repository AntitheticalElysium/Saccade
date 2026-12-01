"""The location stage's estimator and the world's read, batched over lanes (streams in training, episodes in stage
A and the readings) on the GPU.

The location code is the only location state (11-24): every frame stores its code, the transition turns the sensed or
predicted motion into a step of it, and the camera is a learned code offset per screen cell. Where a code change must
be weighed against the motion sense's uncertainty, it is read back through the transition (dec, cn).

Recognition is propose then verify (location.candidates, align, decide), and trust comes from independent evidence
(forward, reverse, commit). The world's read is associative (read): the code, what is seen and recency each bring
views into reach, with no coordinate cutoff. profile() times the memory and the read against P1's budget.

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.batch profile
"""
import importlib, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
LM, M = LOC.LM, LOC.LM.M
DEV, NCELL, EXCL, ACC, PH = LOC.DEV, LOC.NCELL, LOC.EXCL, LOC.ACC, LOC.PH
MAP = LM.MAP
KC_ = 25                                                # the read's candidate slots per drawn cell
BUDGET = (12, 8, 4)                                     # views brought into reach per cue: the code, what is seen, recency
NOM, POOL = 512, 48                                     # the code cue: its first frames by similarity, and the distinct
                                                        # places kept as the pool each drawn cell searches
FEAT = 5 + 16 + 1 + 8 + 64 + 1 + 9 + PH + 1 + 1 + 1    # age, token, write conf, light, fine, flag, crop, rel code, sim, unc, dream
REL = slice(104, 104 + PH)                              # the code difference (the read applies its learned map, then cos/sin)
CH = 512                                                # frames per chunk of the dream writes' search (memory-bounded)


class BatchMemory:
    """B lanes, capacity C frames each. mode: 'full' (correction and repair), 'current' (correction of the current
    frame only) or 'none' (no recognition). gate False: proposals are logged, never applied. ref: also score Codex's
    frozen-token reference (stage A's gates). Every frame writes its code, its world cells, its view key and its cells'
    verifier codes. Logs (proposals, candidates, commits) hold codes read back through the transition, for scoring."""

    def __init__(self, parts, B, C, mode="full", gate=True, ref=False):
        self.p, self.B, self.C, self.mode, self.use_gate, self.ref = parts, B, C, mode, gate, ref
        code = parts["code"]
        self.Wt = code.W.detach().T.contiguous()                         # [2, PH]: the transition
        self.wp = code.wp().detach()                                     # [2, PH]: a code read back as motion
        self.psi = code.psi.detach()                                     # [NCELL, PH]: the camera code
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=DEV, dtype=dt)
        self.TH, self.var, self.R = z(B, C, PH), z(B, C), z(B, C, PH)    # codes; R: repairs added to earlier frames
        self.trail = z(B, C, dt=torch.long)
        self.vkey = z(B, C, 32); self.ucode = z(B, C, NCELL, LOC.EMB, dt=torch.float16)
        self.rawkey = z(B, C, 16) if ref else None
        self.wm = z(B, C, NCELL, dt=torch.bool)
        self.anch = z(B, C, dt=torch.bool)                               # the view is anchored: connected to the map
        self.tok = z(B, C, NCELL, 16, dt=torch.float16); self.light = z(B, C, 8)
        self.g = z(B, C, 9, 64, dt=torch.float16); self.win = torch.full((B, C, 9), -1, dtype=torch.long, device=DEV)
        self.unc = z(B, C); self.dream = z(B, C, dt=torch.bool)
        self.anchor = z(B, dt=torch.long); self.var_since = z(B); self.cur = z(B, dt=torch.long)
        self.lost = z(B, dt=torch.bool); self.n_trails = torch.ones(B, dtype=torch.long, device=DEV)
        self.rec_t = torch.full((B, ACC), -10 ** 9, dtype=torch.long, device=DEV); self.rec_d = z(B, ACC, PH)
        self.n = z(B, dt=torch.long)                                     # frames written
        H = LOC.HYP                                                      # evidence: the motion-only code, the tracked
        self.path = z(B, PH); self.path_next = z(B, PH); self.Pf = z(B, C, PH)   # offset, the correction hypotheses
        self.dtrack = z(B, PH)                                           # (offset to the motion-only code, supports, the
        self.hd = z(B, H, PH); self.hn = z(B, H, dt=torch.long)          # last support's viewpoint and stored view, the
        self.hx = z(B, H, PH); self.hxf = z(B, H, PH); self.hV = z(B, H)  # variance then, its time and trail), and reverse
        self.ht = torch.full((B, H), -1, dtype=torch.long, device=DEV); self.htr = z(B, H, dt=torch.long)
        self.hf0 = z(B, H, dt=torch.long); self.hf1 = z(B, H, dt=torch.long)   # the supports' stored frames (first, last)
        self.hx0 = z(B, H, PH); self.hl = z(B, H); self.hmin = z(B, H)   # first viewpoint; summed and least match logit/prob
        self.hrv = z(B, H, dt=torch.bool); self.hrt = z(B, H, dt=torch.bool)   # a reference reverse-verified / from a commit
        self.pv_x0 = z(B, C, PH); self.pv_l = z(B, C); self.pv_min = z(B, C)
        self.cands = [[] for _ in range(B)]                              # commit candidates: (kind, t, target, feats, light, pose, p)
        self.revv = z(B, C, dt=torch.bool)                               # the view was verified by the reverse path
        self.pv_n = z(B, C, dt=torch.long); self.pv_d = z(B, C, PH); self.pv_x = z(B, C, PH)   # support for provisional views
        self.root = z(B, C, dt=torch.long); self.root_cur = z(B, dt=torch.long); self.n_root = z(B, dt=torch.long)
        self.commits = [[] for _ in range(B)]                            # per lane: (kind, t, frame, before, after, supports)
        self.frames = torch.arange(C, device=DEV)
        self._applied = torch.zeros((), dtype=torch.long, device=DEV); self._proposals = torch.zeros((), dtype=torch.long, device=DEV)
        self._verified = torch.zeros((), dtype=torch.long, device=DEV)
        self._vo_used = torch.zeros((), dtype=torch.long, device=DEV); self._vo_asked = torch.zeros((), dtype=torch.long, device=DEV)
        self.vo = bool(parts.get("vo", True)) and os.environ.get("VO", "1") != "0"   # tracking by consecutive views (11-24)
        self.mdn = None; self.mstep = z(B, PH); self.mvar = z(B)
        self.log = [[] for _ in range(B)]                                # per lane: (t, feats, delta, accept, admitted, forward, frame, bin)
        self.keep_log = False
        self.last = None                                                 # the last step's alignments (ref: diagnostics)
        self.last_read = None                                            # the last read's candidates (frame, cell, ok)
        self.align_views = os.environ.get("ALIGN_VIEWS", "0") == "1"     # 11-25: key-nominated views aligned. Off: built,
                                                                         # measured null on drifted frames (RESULTS), the
                                                                         # user's call
        self.last_aligned = None

    def reset(self, lanes):
        if not len(lanes):
            return
        for a in (self.TH, self.var, self.R, self.vkey, self.ucode, self.light, self.unc):
            a[lanes] = 0
        if self.rawkey is not None:
            self.rawkey[lanes] = 0
        for a in (self.trail, self.wm, self.anch, self.dream, self.anchor, self.cur, self.lost, self.n):
            a[lanes] = 0
        self.tok[lanes] = 0; self.g[lanes] = 0; self.win[lanes] = -1
        self.var_since[lanes] = 0; self.n_trails[lanes] = 1; self.rec_t[lanes] = -10 ** 9; self.rec_d[lanes] = 0
        for a in (self.path, self.path_next, self.Pf, self.dtrack, self.hd, self.hn, self.hx, self.hxf, self.hV, self.htr, self.hf0, self.hf1, self.revv,
                  self.hx0, self.hl, self.hmin, self.hrv, self.hrt, self.pv_x0, self.pv_l, self.pv_min,
                  self.pv_n, self.pv_d, self.pv_x, self.root, self.root_cur, self.n_root):
            a[lanes] = 0
        self.ht[lanes] = -1
        for b in lanes.tolist():
            self.log[b] = []; self.commits[b] = []; self.cands[b] = []

    # ------------------------------------------------------------------ the code

    def step_code(self, m):
        """A motion [..., 2] as a step of the code [..., PH]."""
        return m @ self.Wt

    def dec(self, th):
        """A code, or a change of it, read back through the transition: the motion that would produce it."""
        return th @ self.wp.T

    def cn(self, d):
        """The size of a code change, as the largest component of the motion that would produce it."""
        return self.dec(d).abs().amax(-1)

    # ------------------------------------------------------------------ before the frame

    def predict(self, t, a, d, sensed):
        """t [B] frame index (> 0), a [B] command, d [B, 2] sensed displacement, sensed [B] bool -> the predicted code
        [B, PH] (the motion-only code plus the tracked offset) and the step's variance [B] (motion units)."""
        bi = torch.arange(self.B, device=DEV)
        tp, lt = self.tok[bi, (t - 1).clamp(min=0)].float(), self.light[bi, (t - 1).clamp(min=0)]
        mode, var = self.p["motion"].mode(tp, lt, a)
        self.mdn = self.p["motion"](tp, lt, a)                           # the motion prior, for consecutive-view alignment
        mc = self.step_code(mode)
        self.mstep = torch.where(sensed[:, None], torch.zeros_like(mc), mc); self.mvar = var
        stepc = torch.where(sensed[:, None], self.step_code(d), mc)
        self.motion_used = torch.where(sensed[:, None], d, mode)         # the committed motion, which the world is told (11-25)
        path = torch.where((t == 0)[:, None], torch.zeros_like(self.path), self.path + stepc)
        self.path_next = path                                            # the motion-only code, kept apart (Codex)
        v = torch.where(sensed, torch.full_like(var, LOC.SENSED_VAR), var)
        return path + self.dtrack, torch.where(t == 0, torch.full_like(v, LOC.SENSED_VAR), v)

    def read(self, t, xq, TH=None, budget=None):
        """The world's read for frame t [B], drawn at code xq [B, PH] (11-24: associative, no coordinate cutoff). The
        current trail's sightings written before t are brought into reach by three cues:
        - the code, per drawn cell, as TEM-t's query: the views whose code is most similar to the drawn view's (512 first,
          then one view per place, newest first on ties: a pool of 48 places), and in them each drawn cell's most similar
          sightings, at most `budget[0]`, one per view;
        - what is seen: views whose key is nearest that of the latest real frame (available before the target);
        - recency: the latest views.
        For the last two, the candidate is the view's cell whose code best matches the drawn cell's. A view the key
        nominated is first aligned with the latest frame (the verifier's hypotheses, with "none"); where the best is more
        likely right than wrong, the predicted move since that frame is composed onto it and the view's cells are matched
        from that pose, so evidence, not a possibly drifted code, picks them (AGENT.md decision 6 point 5, 11-25; Codex).
        Otherwise the drawn code is used. A view is offered to
        a drawn cell once: the later cues skip the views that cell already holds (11-25: the pool, not the cell's own
        choices, had been marked as taken, so a small store filled 12 of 24 slots; Codex). Each candidate
        carries its code difference (the read's relative code) and similarity; candidates are ordered by similarity.
        Returns the features [B, 63, 25, FEAT] and each drawn cell's best candidate (frame, cell, ok); all candidates
        stay in last_read."""
        TH = self.TH if TH is None else TH
        k1, k2, k3 = budget or BUDGET
        B, bi = self.B, torch.arange(self.B, device=DEV)
        tab = LOC.pair_tables(self.p)
        cells = tab["cells"]; nW = len(cells)
        world = tab["world"][:MAP]
        out = torch.zeros(B, MAP, KC_, FEAT, device=DEV)
        self.last_read = None
        Fm = int(t.max())
        if Fm == 0 or nW == 0:
            return out, None
        fr_ = self.frames[:Fm]
        valid = (fr_[None] < t[:, None]) & self.wm[:, :Fm].any(-1) & (self.trail[:, :Fm] == self.cur[:, None])
        rec = 1e-6 * fr_.float() / Fm                                    # exact ties: newer first
        q = xq[:, None] + self.psi[:MAP][None]                           # [B, 63, PH]
        qc, qs = q.cos(), q.sin()
        held = torch.zeros(B, MAP, Fm, dtype=torch.bool, device=DEV)    # the views each drawn cell already holds

        def match(views, vok, qv=None):
            """Each drawn cell's similarity to each view's world cells, and the best cell per view [B, 63, K]; qv
            [B, K, 63, PH]: a query per view (aligned views), else the drawn cells' codes."""
            E = TH[bi[:, None], views][:, :, None] + self.psi[cells][None, None]       # [B, K, nW, PH]
            wmc = self.wm[bi[:, None], views][:, :, cells] & vok[..., None]
            if qv is None:
                sim = (torch.einsum("bcp,bknp->bckn", qc, E.cos()) + torch.einsum("bcp,bknp->bckn", qs, E.sin())) / PH
            else:
                sim = (torch.einsum("bkcp,bknp->bckn", qv.cos(), E.cos()) + torch.einsum("bkcp,bknp->bckn", qv.sin(), E.sin())) / PH
            sb, nb = sim.masked_fill(~wmc[:, None], -float("inf")).max(-1)
            return sb, nb

        def aligned(views, vok):
            """Each nominated view aligned with the latest frame: the drawn frame's query in that view's frame
            [B, K, 63, PH] (the drawn code where no alignment is more likely right than wrong)."""
            cc, tp = self.p["cell"], (t - 1).clamp(min=0)
            uq = self.ucode[bi, tp][:, cells].float()
            uc = self.ucode[bi[:, None], views][:, :, cells].float()
            z = cc.evidence(torch.einsum("bce,bkde->bkcd", uq, uc))
            wmc = self.wm[bi[:, None], views][:, :, cells]
            xh, score, ovl = LOC.align(tab, z, wmc, TH[bi[:, None], views], vok, key="dcode")   # [B, K, nD, PH]
            Lg = score.masked_fill(ovl == 0, -float("inf"))
            Z = torch.logsumexp(torch.cat([Lg, cc.nu.expand(*Lg.shape[:2], 1)], -1), -1)
            best = Lg.argmax(-1)
            pb = torch.exp(torch.gather(Lg, 2, best[..., None])[..., 0] - Z)
            ok = (pb >= LOC.ADMIT) & vok & (t > 0)[:, None]
            x_prev = torch.gather(xh, 2, best[..., None, None].expand(-1, -1, 1, PH))[:, :, 0]
            xd = torch.where(ok[..., None], x_prev + (xq - TH[bi, tp])[:, None], xq[:, None].expand_as(x_prev))
            self.last_aligned = (ok.sum(), vok.sum())
            return xd[:, :, None] + self.psi[:MAP][None, None]

        F_parts, C_parts, S_parts, Q_parts = [], [], [], []              # Q: each candidate's query code
        nheld = 0                                                        # the most views any drawn cell holds so far
        if k1:
            s1 = (torch.cos(TH[:, :Fm] - xq[:, None]).mean(-1) + rec).masked_fill(~valid, -float("inf"))
            kk = min(NOM, Fm)
            sv, si = s1.topk(kk, dim=-1)
            okk = torch.isfinite(sv)
            D = self.dec(torch.gather(TH, 1, si[..., None].expand(-1, -1, PH)))
            close = (D[:, :, None] - D[:, None]).abs().amax(-1) < LOC.WIDTH
            earlier = torch.ones(kk, kk, dtype=torch.bool, device=DEV).tril(-1)
            first = okk & ~(close & earlier & okk[:, None, :]).any(-1)
            order = torch.argsort((~first).to(torch.int8), dim=-1, stable=True)[:, :POOL]
            pool, pok = torch.gather(si, 1, order), torch.gather(first, 1, order)
            sb, nb = match(pool, pok)                                    # [B, 63, P]
            kq = min(k1, pool.shape[1])
            sv1, j1 = sb.topk(kq, dim=-1)
            f1 = torch.gather(pool[:, None].expand(-1, MAP, -1), 2, j1)
            held = held | torch.zeros_like(held).scatter(2, f1, torch.isfinite(sv1)); nheld = kq
            F_parts.append(f1); C_parts.append(torch.gather(nb, 2, j1)); S_parts.append(sv1)
            Q_parts.append(q[:, :, None].expand(-1, -1, kq, -1))
        for cue, (k, score) in enumerate(((k2, lambda: torch.einsum("bd,bfd->bf", self.vkey[bi, (t - 1).clamp(min=0)], self.vkey[:, :Fm]) + rec),
                                          (k3, lambda: fr_.float()[None].expand(B, -1)))):
            if k:                                                        # the cue's best views, enough that each cell
                s = score().masked_fill(~valid, -float("inf"))           # still has k after skipping those it holds
                sv, si = s.topk(min(k + nheld, Fm), dim=-1)
                vok = torch.isfinite(sv)
                qv = aligned(si, vok) if cue == 0 and self.align_views else None
                sb, nb = match(si, vok, qv)                              # [B, 63, K']
                fs = si[:, None].expand(-1, MAP, -1)
                free = vok[:, None] & ~torch.gather(held, 2, fs)
                Kp = si.shape[1]
                keep = free & (free.cumsum(-1) <= k)                     # each cell's first k free views, in the cue's order
                ks = min(k, Kp)
                j = torch.where(keep, Kp - torch.arange(Kp, device=DEV), 0).topk(ks, dim=-1).indices
                kj = torch.gather(keep, 2, j); fj = torch.gather(fs, 2, j)
                held = held | torch.zeros_like(held).scatter(2, fj, kj); nheld += ks
                F_parts.append(fj); C_parts.append(torch.gather(nb, 2, j))
                S_parts.append(torch.gather(sb, 2, j).masked_fill(~kj, -float("inf")))
                Q_parts.append(q[:, :, None].expand(-1, -1, ks, -1) if qv is None
                               else torch.gather(qv.permute(0, 2, 1, 3), 2, j[..., None].expand(-1, -1, -1, PH)))
        f_ = torch.cat(F_parts, -1); nb = torch.cat(C_parts, -1); sb = torch.cat(S_parts, -1)   # [B, 63, K]
        qd = torch.cat(Q_parts, 2)                                       # [B, 63, K, PH]
        K = f_.shape[-1]
        ok = torch.isfinite(sb) & world[None, :, None]
        sb = torch.where(ok, sb, torch.full_like(sb, -2.0))
        s_, so = sb.sort(-1, descending=True)
        ok = torch.gather(ok, 2, so); nb = torch.gather(nb, 2, so); f_ = torch.gather(f_, 2, so)
        qd = torch.gather(qd, 2, so[..., None].expand(-1, -1, -1, PH))
        c_ = cells[nb]
        bi3 = bi[:, None, None]
        age = (t[:, None, None] - f_).float()
        agef = LM.PR.age_features(age, ok)
        tok = self.tok[bi3, f_, c_].float()
        wconf = (1 / (1 + self.unc[bi3, f_]))[..., None]
        light = self.light[bi3, f_]
        w9 = self.win[bi3, f_]
        hitj = w9 == c_[..., None]
        fpres = hitj.any(-1) & ok
        j = hitj.float().argmax(-1)
        fine = self.g[bi3, f_, j].float() * fpres[..., None]
        crop = F.one_hot(j, 9).float() * fpres[..., None]
        rel = TH[bi3, f_] + self.psi[c_] - qd
        unc = self.unc[bi, (t - 1).clamp(min=0)][:, None, None, None].expand(-1, MAP, K, 1)
        dre = self.dream[bi3, f_].float()[..., None]
        f = torch.cat([agef, tok, wconf, light, fine, fpres[..., None].float(), crop, rel, s_[..., None], unc, dre], -1)
        out[:, :, :K] = f * ok[..., None]
        self.last_read = (f_, c_, ok)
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
        """Frame t [B] observed (lanes in `active`): place it at code x (the motion-only code plus the tracked offset),
        recognise, weigh the evidence, maybe commit (and repair), write."""
        B = self.B
        act = active
        self.path = torch.where(act[:, None], self.path_next, self.path)
        if self.vo:                                                      # tracking: align with the previous real view
            x, var = self.track(t, p, v, x, var, act & ~sensed_now & (t > 0))
        self.put(self.TH, t, x, act); self.put(self.var, t, var, act); self.put(self.Pf, t, self.path, act)
        self.var_since = torch.where(act, self.var_since + var, self.var_since)
        newly = act & ~self.lost & (self.var_since > LOC.WIDTH ** 2)
        self.lost |= newly
        self.cur = torch.where(newly, self.n_trails, self.cur); self.n_trails = self.n_trails + newly.long()
        self.put(self.trail, t, self.cur, act)
        if self.mode != "none":
            provisional = self.var_since > LOC.VAR_MATCH                 # the current pose, before this frame's evidence
            pr = self.propose(t, p, v, act & (t > 0), provisional)
            if pr is not None:
                has, delta, f, trl, bf, bd = pr
                f[:, LOC.F_SENSED] = sensed_now.float()
                big = self.cn(delta) > LOC.WIDTH                         # the gate's agreement feature
                upd = has & big
                old = self.rec_t < (t - ACC + 1)[:, None]
                self.rec_t = torch.where(upd[:, None] & old, torch.full_like(self.rec_t, -10 ** 9), self.rec_t)
                slot = F.one_hot(t % ACC, ACC).bool() & upd[:, None]
                self.rec_t = torch.where(slot, t[:, None], self.rec_t); self.rec_d = torch.where(slot[..., None], delta[:, None], self.rec_d)
                live = self.rec_t >= (t - ACC + 1)[:, None]
                cons_big = (live & (self.cn(self.rec_d - delta[:, None]) < LOC.WIDTH)).sum(-1)
                f[:, LOC.F_CONS] = torch.where(big, cons_big.float() / ACC, torch.ones_like(f[:, LOC.F_CONS]))
                acc = self.p["gate"](f, v) if self.use_gate else torch.zeros(B, device=DEV)
                if self.p.get("platt") is not None:                      # a calibrated probability, admitted when more likely
                    pr = self.calibrated(acc, "platt")                   # right than wrong
                    adm = has & (pr >= LOC.ADMIT) & self.use_gate
                else:
                    theta = self.p.get("theta", 0.5); pr = acc
                    adm = has & (acc > (2.0 if theta is None else theta)) & self.use_gate
                self._proposals += has.sum()
                if self.keep_log:
                    hl = torch.nonzero(has)[:, 0]
                    fwd_f = provisional.float()                          # 1 forward (current pose), 0 reverse (a stored view)
                    tc, fc, dc, ac, oc, gc, bc, ddc = (z[hl].cpu() for z in (t, f, self.dec(delta), acc, adm, fwd_f, bf, bd))
                    for j, b in enumerate(hl.tolist()):
                        self.log[b].append((int(tc[j]), fc[j], dc[j], float(ac[j]), bool(oc[j]), float(gc[j]), int(bc[j]), ddc[j]))
                xb = self.TH[torch.arange(B, device=DEV), t] + delta
                if self.ref:
                    self.last_ev = (has, acc, adm, provisional, xb, bf)
                self.forward(t, adm & provisional, xb, bf, trl, pr, v)
                self.reverse(t, adm & ~provisional, xb, bf, pr, v)
        tab = LOC.pair_tables(self.p)
        cells = tab["cells"]
        self.put(self.vkey, t, self.p["key"](p[:, cells], v), act)
        self.put(self.ucode, t, self.p["cell"](p, v), act)
        if self.rawkey is not None:
            self.put(self.rawkey, t, p[:, cells].float().mean(1), act)
        self.put(self.wm, t, tab["world"].expand(B, -1), act)
        self.put(self.anch, t, self.var_since <= LOC.VAR_MATCH, act)    # trusted when written from a trusted pose
        self.put(self.root, t, self.root_cur, act)
        self.put(self.tok, t, p, act); self.put(self.light, t, v, act); self.put(self.g, t, g, act)
        self.put(self.win, t, M.window(fix), act); self.put(self.unc, t, self.var_since.sqrt(), act)
        self.n = torch.where(act, torch.maximum(self.n, t + 1), self.n)

    def track(self, t, p, v, x, var, m):
        """Consecutive-view alignment (visual odometry) where the motion sense is withheld. Once frame t arrives, the
        verifier scores every alignment of it with frame t - 1; each alignment's evidence is combined with the motion
        model's prior for the motion it implies (Bayes: verifier score + the log probability that the step lands within
        the location's tolerance of that motion, 11-25), against the verifier's
        "none of these" answer at the prior's best. Where the best alignment is more likely right than wrong, its code
        step replaces the predicted one, and the step's variance becomes (1 - p) of the predicted variance. ORB-SLAM's
        tracking thread, RatSLAM's scanline odometry, optic flow in the entorhinal code and the honeybee's visually
        driven odometer."""
        if not bool(m.any()):
            return x, var
        B, bi = self.B, torch.arange(self.B, device=DEV)
        tab = LOC.pair_tables(self.p); cells, dvec = tab["cells"], tab["dvec"]
        cc = self.p["cell"]
        tp = (t - 1).clamp(min=0)
        uq = cc(p[:, cells], v)
        up = self.ucode[bi, tp][:, cells].float()
        z = cc.evidence(torch.einsum("bce,bde->bcd", uq, up))[:, None]
        wp = self.wm[bi, tp][:, cells][:, None]
        _, score, ovl = LOC.align(tab, z, wp, self.TH[bi, tp][:, None], torch.ones(B, 1, dtype=torch.bool, device=DEV), key="dcode")
        lp, mu, ls = self.mdn
        prior = LOC.box_logprob(lp, mu, ls, dvec[None].expand(B, -1, -1), LOC.WIDTH)   # log P(motion | view, command) [B, nD]
        L = (score[:, 0] + prior).masked_fill(ovl[:, 0] == 0, -float("inf"))
        none = cc.nu + prior.max(-1).values
        Z = torch.logsumexp(torch.cat([L, none[:, None]], -1), -1)
        best = L.argmax(-1)
        pb = torch.exp(L[bi, best] - Z)
        use = m & (pb >= LOC.ADMIT)
        new_path = self.path - self.mstep + tab["dcode"][best]
        self.path = torch.where(use[:, None], new_path, self.path)
        x = torch.where(use[:, None], new_path + self.dtrack, x)
        v_new = (1 - pb) * self.mvar + pb * LOC.SENSED_VAR
        var = torch.where(use, v_new, var)                               # the step then accumulates it
        self._vo_used += use.sum(); self._vo_asked += m.sum()
        return x, var

    def propose(self, t, p, v, act, provisional):
        """Recognition for the lanes in act with t - EXCL > 0. The pool is chosen before the shortlist: a provisional
        pose searches trusted views (evidence about itself), a trusted pose searches provisional views (evidence about
        them; the reverse path). The whole-view key proposes candidate views (distinct places, plus the pool's views
        nearest the motion-only code), every alignment of each with the current view is scored by the bounded cell code,
        and the verifier answers (location.decide). Returns has, Δ (a code change from the tracked pose), the gate's
        features, the best candidate's trail, its frame and its alignment's motion."""
        self.last = None
        Fn = t - EXCL
        act = act & (Fn > 0)
        Fm = int(Fn.max())                                               # the one host sync of the step
        tab = LOC.pair_tables(self.p)
        cells = tab["cells"]
        if Fm <= 0 or not len(cells):
            return None
        B, bi = self.B, torch.arange(self.B, device=DEV)
        pool = torch.where(provisional[:, None], self.anch[:, :Fm], ~self.anch[:, :Fm])
        valid = (self.frames[None, :Fm] < Fn[:, None]) & self.wm[:, :Fm].any(-1) & pool & act[:, None]
        x_now = self.TH[bi, t]
        D = self.dec(self.TH[:, :Fm])
        tq = p[:, cells]
        kq = self.p["key"](tq, v)
        cand, cv = LOC.candidates(torch.einsum("bd,bfd->bf", kq, self.vkey[:, :Fm]), D, valid, self.dec(self.path))
        THc = self.TH[bi[:, None], cand]
        wmc = self.wm[bi[:, None], cand][:, :, cells]
        uq = self.p["cell"](tq, v)
        uc = self.ucode[bi[:, None], cand][:, :, cells].float()
        z = self.p["cell"].evidence(torch.einsum("bce,bkde->bkcd", uq, uc))
        xh, score, ovl = LOC.align(tab, z, wmc, THc, cv, key="dcode")
        has, xb, best, f = LOC.decide(self.p["cell"].nu, xh, score, ovl, x_now, self.var_since, self.lost,
                                      self.unc[bi[:, None], cand] ** 2, provisional, dec=self.dec)
        has = has & act
        nD = len(tab["NP"])
        if self.ref:
            fr = cand[:, :, None].expand(-1, -1, nD).flatten(1)
            self.last = {"learned": (xh.flatten(1, 2), ovl.flatten(1), xb, has, score.flatten(1), fr, f,
                                     THc[:, :, None].expand(-1, -1, nD, -1).flatten(1, 2)),
                         "ref": self.reference(tab, tq, x_now, valid, Fm, act, D), "provisional": provisional.clone()}
        bf = cand[bi, best // nD]
        return has, xb - x_now, f, self.trail[bi, bf], bf, tab["dvec"][best % nD]

    def reference(self, tab, tq, x_now, valid, Fm, act, D):
        """Codex's frozen-token reference (diagnostic only): the shortlist by mean raw token (L1), and alignments scored
        by the mean L1 between raw tokens over the shared cells, with at least 16 shared."""
        B, bi, cells = self.B, torch.arange(self.B, device=DEV), tab["cells"]
        d = (self.rawkey[:, :Fm] - tq.float().mean(1)[:, None]).abs().mean(-1)
        cand, cv = LOC.candidates(-d, D, valid, self.dec(x_now))
        K, nW = cand.shape[1], len(cells)
        THc = self.TH[bi[:, None], cand]
        wmc = self.wm[bi[:, None], cand][:, :, cells]
        tc = self.tok[bi[:, None], cand][:, :, cells].float()
        l1 = torch.cdist(tq.float()[:, None].expand(B, K, nW, 16).reshape(B * K, nW, 16), tc.reshape(B * K, nW, 16), p=1).view(B, K, nW, nW)
        xh, score, ovl = LOC.align(tab, -l1, wmc, THc, cv, key="dcode")
        hv = (ovl >= 16).flatten(1)
        m = (score / ovl.clamp(min=1)).flatten(1).masked_fill(~hv, -float("inf"))
        xf = xh.flatten(1, 2)
        return xf, ovl.flatten(1), xf[bi, m.argmax(-1)], hv.any(-1) & act

    def calibrated(self, p, key):
        """A gate's raw output mapped to a calibrated probability (Platt scaling fitted on calibration episodes)."""
        ab = self.p.get(key)
        if ab is None:
            return p
        z = torch.logit(p.clamp(1e-6, 1 - 1e-6))
        return torch.sigmoid(ab[0] * z + ab[1])

    def decide_commit(self, cand, f, light):
        """The commit gate's decision for the candidates in cand. Under stage A's collection policy (parts
        "commit_policy" == "all", set only while it collects) every candidate commits; otherwise a missing or uncalibrated
        commit gate changes nothing (11-25: a missing gate had meant committing everything, which evaluation could reach;
        Codex)."""
        g = self.p.get("commit")
        if self.p.get("commit_policy") == "all":
            return cand, torch.ones_like(f[:, 0])
        if g is None or self.p.get("commit_platt") is None:
            return torch.zeros_like(cand), torch.zeros_like(f[:, 0])
        pc = self.calibrated(g(f, light), "commit_platt")
        return cand & (pc >= LOC.RISK), pc

    def forward(self, t, m, xb, bf, trl, pr, light):
        """Evidence about the current, provisional pose. A measurement is the code change from the motion-only code that
        the alignment implies, δ = x̂ - path, with pr its calibrated probability of being right.
        - It must agree with the motion history: δ, read back as motion, within τ standard deviations of the variance
          accumulated since the last commit (ROVER; Kimera's odometry check; τ fitted on calibration trajectories).
        - It supports a hypothesis it agrees with: within WIDTH, plus τ times the unsensed motion since that hypothesis's
          last support (the offset may change across further unsensed motion).
        - It is independent support when the current viewpoint differs by at least a cell (the camera code's spacing)
          from the last support's; the stored view may repeat (ORB-SLAM3 verifies from other current-side views).
        - From LOC.SUPPORTS supports, the commit gate decides from the accumulated evidence; otherwise a new
          measurement starts a hypothesis in the weakest slot.
        - The leading hypothesis moves the tracked pose; the motion-only code and the other hypotheses stay alive."""
        B, H, bi = self.B, LOC.HYP, torch.arange(self.B, device=DEV)
        tau = float(self.p.get("tau") or 3.0)
        d, V = xb - self.path, self.var_since
        lg = torch.logit(pr.clamp(1e-6, 1 - 1e-6))
        m = m & (self.cn(d) <= tau * (V + LOC.VAR_MATCH).sqrt())
        live = self.hn > 0
        cons = live & (self.cn(d[:, None] - self.hd) <= LOC.WIDTH + tau * (V[:, None] - self.hV).clamp(min=0).sqrt())
        key = self.hn.float() * 1e7 + self.ht.float()
        j = torch.where(cons, key, torch.full_like(key, -float("inf"))).argmax(-1)
        indep = self.cn(self.path - self.hx[bi, j]) >= LOC.CELL
        inc = m & cons.any(-1) & indep
        new = m & ~cons.any(-1)
        slot = torch.where(inc, j, torch.where(live, key, torch.full_like(key, -1.0)).argmin(-1))
        oh = F.one_hot(slot, H).bool() & (inc | new)[:, None]
        on = oh & new[:, None]
        rv, rt = self.revv[bi, bf], self.root[bi, bf] > 0
        self.hn = torch.where(oh, torch.where(inc[:, None], self.hn + 1, torch.ones_like(self.hn)), self.hn)
        put = lambda a, val: torch.where(oh.view(B, H, *([1] * (a.dim() - 2))), val, a)
        put0 = lambda a, val: torch.where(on.view(B, H, *([1] * (a.dim() - 2))), val, a)
        self.hd = put(self.hd, d[:, None]); self.hx = put(self.hx, self.path[:, None]); self.hxf = put(self.hxf, self.TH[bi, bf][:, None])
        self.hV = put(self.hV, V[:, None]); self.ht = put(self.ht, t[:, None]); self.htr = put(self.htr, trl[:, None])
        self.hf1 = put(self.hf1, bf[:, None]); self.hf0 = put0(self.hf0, bf[:, None]); self.hx0 = put0(self.hx0, self.path[:, None])
        self.hl = torch.where(on, lg[:, None], torch.where(oh, self.hl + lg[:, None], self.hl))
        self.hmin = torch.where(on, pr[:, None], torch.where(oh, torch.minimum(self.hmin, pr[:, None]), self.hmin))
        self.hrv = torch.where(on, rv[:, None], self.hrv | (oh & rv[:, None])); self.hrt = torch.where(on, rt[:, None], self.hrt | (oh & rt[:, None]))
        live = self.hn > 0
        lead = torch.where(live, self.hn.float() * 1e7 + self.ht.float(), torch.full_like(key, -float("inf"))).argmax(-1)
        self.dtrack = torch.where(live.any(-1)[:, None], self.hd[bi, lead], torch.zeros_like(self.dtrack))
        n = self.hn[bi, slot]
        cand = (inc | new) & (n >= LOC.SUPPORTS)
        other = torch.where(F.one_hot(slot, H).bool(), torch.zeros_like(self.hn), self.hn).amax(-1)
        f = torch.stack([n.float() / 10, self.hl[bi, slot] / n.clamp(min=1) / 10, self.hmin[bi, slot],
                         self.cn(self.hx[bi, slot] - self.hx0[bi, slot]) / 4,
                         (self.cn(d) / (V + LOC.VAR_MATCH).sqrt()).clamp(max=20) / 10, V.sqrt().clamp(max=20) / 4,
                         other.float() / n.clamp(min=1).float(), self.hrv[bi, slot].float(), self.hrt[bi, slot].float()], -1)
        ok, pc = self.decide_commit(cand, f, light)
        if self.keep_log and bool(cand.any()):
            x_new = self.dec(self.path + d)
            for b in torch.nonzero(cand)[:, 0].tolist():
                self.cands[b].append(("forward", int(t[b]), int(t[b]), f[b].cpu(), light[b].cpu(), x_new[b].cpu(), float(pc[b])))
        self.commit(t, ok, self.hd[bi, slot], self.htr[bi, slot], (self.hf0[bi, slot], self.hf1[bi, slot]))

    def reverse(self, t, m, xb, bf, pr, light):
        """Evidence about a provisional stored view from a trusted current pose: the same operation in the other
        direction. The alignment says view f's code is off by δ = x_now - x̂.
        - It must agree with that view's own uncertainty when written (τ standard deviations).
        - It supports the view's pending correction if it agrees within WIDTH, from a current viewpoint at least a cell
          from the last support's.
        - From LOC.SUPPORTS supports, the same commit gate decides; a committed view is corrected and trusted, and its
          entries move with it."""
        B, bi = self.B, torch.arange(self.B, device=DEV)
        tau = float(self.p.get("tau") or 3.0)
        d, f = self.TH[bi, t] - xb, bf
        lg = torch.logit(pr.clamp(1e-6, 1 - 1e-6))
        uv = self.unc[bi, f] ** 2
        m = m & ~self.anch[bi, f] & (self.cn(d) <= tau * (uv + LOC.VAR_MATCH).sqrt())
        n0, d0, x0 = self.pv_n[bi, f], self.pv_d[bi, f], self.pv_x[bi, f]
        cons = (n0 > 0) & (self.cn(d - d0) <= LOC.WIDTH)
        inc = m & cons & (self.cn(self.path - x0) >= LOC.CELL)
        new = m & ~cons
        n1 = torch.where(inc, n0 + 1, torch.where(new, torch.ones_like(n0), n0))
        w = inc | new
        x0n = torch.where(new[:, None], self.path, self.pv_x0[bi, f])
        l1 = torch.where(new, lg, torch.where(inc, self.pv_l[bi, f] + lg, self.pv_l[bi, f]))
        mn = torch.where(new, pr, torch.where(inc, torch.minimum(self.pv_min[bi, f], pr), self.pv_min[bi, f]))
        cand = w & (n1 >= LOC.SUPPORTS)
        rt = (self.root_cur > 0).float()
        fe = torch.stack([n1.float() / 10, l1 / n1.clamp(min=1) / 10, mn, self.cn(self.path - x0n) / 4,
                          (self.cn(d) / (uv + LOC.VAR_MATCH).sqrt()).clamp(max=20) / 10, uv.sqrt().clamp(max=20) / 4,
                          torch.zeros_like(mn), torch.zeros_like(mn), rt], -1)
        ok, pc = self.decide_commit(cand, fe, light)
        if self.keep_log and bool(cand.any()):
            tgt = self.dec(self.TH[bi, f] + d)
            for b in torch.nonzero(cand)[:, 0].tolist():
                self.cands[b].append(("reverse", int(t[b]), int(f[b]), fe[b].cpu(), light[b].cpu(), tgt[b].cpu(), float(pc[b])))
        self.pv_n[bi, f] = torch.where(ok, torch.zeros_like(n1), n1)
        self.pv_d[bi, f] = torch.where(w[:, None], d, d0); self.pv_x[bi, f] = torch.where(w[:, None], self.path, x0)
        self.pv_x0[bi, f] = x0n; self.pv_l[bi, f] = l1; self.pv_min[bi, f] = mn
        before = self.TH[bi, f].clone()
        self.TH[bi, f] = torch.where(ok[:, None], before + d, before); self.R[bi, f] = self.R[bi, f] + d * ok[:, None]
        self.anch[bi, f] = self.anch[bi, f] | ok; self.revv[bi, f] = self.revv[bi, f] | ok
        self.root[bi, f] = torch.where(ok, self.root_cur, self.root[bi, f])
        self._verified += ok.sum()
        if self.keep_log and bool(ok.any()):
            db, da = self.dec(before), self.dec(self.TH[bi, f])
            for b in torch.nonzero(ok)[:, 0].tolist():
                self.commits[b].append(("reverse", int(t[b]), int(f[b]), db[b].cpu(), da[b].cpu(), []))

    def commit(self, t, ok, d, trail, sup=None):
        """A confirmed correction d (a code change from the motion-only code) at frames t for the lanes in ok.
        - The current frame moves to path + d.
        - With repair, the frames since the last commit move by their share of the motion variance accumulated (both
          ends fixed), for the read. Those tied to the current frame by sensed motion move rigidly with it and become
          trusted; the interpolated ones stay provisional until verified.
        - Trails merge, and the hypotheses clear."""
        B, bi = self.B, torch.arange(self.B, device=DEV)
        x_new = self.path + d
        before = self.TH[bi, t].clone()
        if self.mode == "full":
            span = (self.frames[None] > self.anchor[:, None]) & (self.frames[None] <= t[:, None])
            cs = torch.cumsum(self.var * span, 1)
            tot = cs[bi, t].clamp(min=1e-12)
            rng = span & (self.frames[None] < t[:, None]) & ok[:, None]
            add = torch.where(rng[..., None], self.Pf + (cs / tot[:, None])[..., None] * d[:, None] - self.TH, torch.zeros_like(self.TH))
            self.TH += add; self.R += add
            tied = rng & ((tot[:, None] - cs) <= LOC.VAR_MATCH)
            self.anch |= tied
            self.root = torch.where(tied, (self.n_root + 1)[:, None], self.root)
        self.TH[bi, t] = torch.where(ok[:, None], x_new, self.TH[bi, t])
        self.path = torch.where(ok[:, None], x_new, self.path)
        self.dtrack = torch.where(ok[:, None], torch.zeros_like(self.dtrack), self.dtrack)
        join = ok & (self.lost | (self.cur != trail))
        self.trail = torch.where(join[:, None] & (self.trail == self.cur[:, None]), trail[:, None], self.trail)
        self.cur = torch.where(join, trail, self.cur)
        self.anchor = torch.where(ok, t, self.anchor)
        self.var_since = torch.where(ok, torch.zeros_like(self.var_since), self.var_since)
        self.lost = self.lost & ~ok
        self.rec_t = torch.where(ok[:, None], torch.full_like(self.rec_t, -10 ** 9), self.rec_t)
        self.hn = torch.where(ok[:, None], torch.zeros_like(self.hn), self.hn)
        self.n_root = self.n_root + ok.long(); self.root_cur = torch.where(ok, self.n_root, self.root_cur)
        self._applied += ok.sum()
        if self.keep_log and bool(ok.any()):
            db, da = self.dec(before), self.dec(self.TH[bi, t])
            for b in torch.nonzero(ok)[:, 0].tolist():
                f0, f1 = (int(sup[0][b]), int(sup[1][b])) if sup is not None else (-1, -1)
                self.commits[b].append(("forward", int(t[b]), int(t[b]), db[b].cpu(), da[b].cpu(),
                                        [(f, int(self.root[b, f]), bool(self.revv[b, f])) for f in (f0, f1) if f >= 0]))


def run_lanes(parts, eps, mode="full", masks=None, hook=None, keep_log=False, post_hook=None, gate=True, ref=False):
    """Episodes as lanes, stepped together. eps: dicts with p, v, g, fix, prev_action [T + 1, ...] and pos (motion
    sensor). masks: per episode, True where the sense is withheld. hook(mem, t, x, active): called before each step
    (the reading's features). Returns the memory and per lane the predicted code before each step [B, C, PH]."""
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
    xpre = torch.zeros(B, C, PH, device=DEV)
    Tt = torch.tensor(T, device=DEV)
    with torch.no_grad():
        for t in range(C):
            tt = torch.full((B,), t, device=DEV, dtype=torch.long)
            active = tt <= Tt
            sensed = ~W[:, t]
            if t == 0:
                x, var = torch.zeros(B, PH, device=DEV), torch.full((B,), LOC.SENSED_VAR, device=DEV)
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
    """Milliseconds per batched step of the memory (prediction, recognition, writes) and of the world's read, for n lanes
    of panel episodes with the training outages, against P1's budget for the component: 0.28 ms per frame-stream."""
    parts = LOC.load()
    eps = []
    for r in torch.load(LM.DATA / "tokens_panel.pt")[:n]:
        T = min(r["T"], frames)
        eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    rng = np.random.default_rng(7)
    masks = [LOC.outage_mask(e["T"], rng) for e in eps]
    tr = [0.0]

    def hook(mem, tt, x, active):
        torch.cuda.synchronize(); t0 = time.time()
        mem.read(tt, x)
        torch.cuda.synchronize(); tr[0] += time.time() - t0
    run_lanes(parts, eps[:2], "full", masks[:2], hook=hook)              # warm-up
    tr[0] = 0.0
    torch.cuda.synchronize(); t0 = time.time()
    mem, _ = run_lanes(parts, eps, "full", masks, hook=hook)
    torch.cuda.synchronize(); dt = time.time() - t0
    steps = max(e["T"] for e in eps) + 1
    res = {"lanes": n, "steps": steps, "ms_per_batched_step_total": 1000 * dt / steps, "ms_per_batched_step_read": 1000 * tr[0] / steps,
           "ms_per_frame_stream": 1000 * dt / steps / n, "budget_ms_per_frame_stream": 0.28,
           "corrections_applied": mem.applied, "proposals": mem.proposals}
    print(json.dumps(res, indent=1))
    (LOC.HERE / "profile_gpu.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"profile": lambda: profile()}[sys.argv[1]]()
