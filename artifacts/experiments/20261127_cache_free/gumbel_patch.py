"""Full fine-tune of P1.5 into C with Gumbel-relaxed patch retrieval (the user, 11-28: "jointly train ... fine tuning
P1.5, both the denoiser and mamba, with no temporal cache, with Gumbel-based patched retrieval ... 1000 updates";
"a full finetune, not training the memory in isolation"; the control runs afterwards if this arm is positive).

**The model.** P1.5 checkpoint 10, the frame read installed (frame_read world.install: fresh), C's structure (temporal
attention off; every percept query reads recent and historical observations through one read), and the read below.

**The read.** Each query reads, in one softmax:
- the 2 most recent stored frames, whole (C's guarantee);
- the candidate 3x3 patches of its group (granularity's 12 groups: nine map blocks, the other periphery, the glimpse,
  the lighting; each stored frame has 10 chunks: its nine 3x3 patches and its lighting token);
- the null.
Each group's candidates are the POOL = 20 chunks of frames before t - 2 with the highest pooled read logit: the read's
own logit (content and time key, rotary place, screen and kind, frame score and age bias) averaged over the chunk's
tokens, the group's queries and the heads. No parameter is added for retrieval: the score is the read's own.
- **Training** (Gumbel Reranking, 2502.11116): the chunks enter the attention through a relaxed top-KEEP mask (KEEP =
  5 of 20, their 20 candidates and @5 evaluation), M = max over KEEP draws of softmax((G + kappa z) / tau), tau 0.5,
  kappa 1.0, z the scores standardised within the pool (their kappa weighs the score against the Gumbel noise; ours
  spread with std 2.3, 11-28). log M is added to the chunk's tokens' logits (their DMA), so the world's loss trains the
  score through the read's own projections.
- **Evaluation**: the top KEEP chunks, mask 1.
Training reads 2 x 82 + 20 x 9 tokens per query (the 2+2 rule reads 4 x 82); evaluation reads 2 x 82 + 5 x 9.

**The recipe** (bench_p1.py's full P1 update, continued_stage_b.py's optimizer): P1.5's streams, chooser, carried
states and AdamW (groups, final rates 1e-5 / 3e-6, moments) for every P1.5 parameter (perception, Mamba, record,
denoiser, heads, harmoniser); the new weights (the read, the frame score, the motion input, C's history modules) at
1e-4 warmed over 100 updates, decay 0.01. P1's full objective (the harmoniser over every loss group, with the forecast
windows and the chooser's gaze rows), 64-step chunks, 2 micro-batches, clip 1.0, the chooser learning.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.gumbel_patch parity | smoke | train [updates] | eval <ckpt> <learned|rule>
"""
import importlib
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import cache_free as C
from . import granularity as GR
from . import routed as RT
from .cache_free import FR, PL, W, D, M, TR, PR, DEV, N, G

TP = importlib.import_module('artifacts.experiments.20261123_step_costs.training_perf')
POOL, KEEP, TAU, KAPPA = 20, 5, 0.5, 1.0
NCH = 10                                                                # chunks per stored frame
TILE = 12                                                               # drawn frames per read tile
OUT = C.OUT / 'gumbel_patch'
NEW_LR, WARMUP, NEW_DECAY = 1e-4, 100, 0.01                             # continued_stage_b.py's new-weight treatment
SAVES = (250, 500, 750, 1000)


def chunk_tables():
    """tok [NCH, 9]: each chunk's stored tokens (-1 pad); chunk_of [N + 1]."""
    pos = torch.arange(N, device=DEV)
    pid = (pos // M.GRID) // 3 * 3 + (pos % M.GRID) // 3
    inp = (pos // M.GRID) % 3 * 3 + (pos % M.GRID) % 3
    tok = torch.full((NCH, 9), -1, dtype=torch.long, device=DEV)
    tok[pid, inp] = pos
    tok[9, 0] = N
    return tok, torch.cat([pid, pid.new_tensor([9])])


def age_features(age):
    lag = torch.log1p(age)
    return torch.stack([lag / 8, age.clamp_max(4) / 4, *(torch.sin(lag * f) for f in (1., 2., 4.)), torch.cos(lag), torch.cos(lag * 2)], -1)


def install(den, parts, stash):
    """C's install, then this read in its place (forward, step and glimpse_step re-bound to it)."""
    old_layers = tuple(b.temporal for b in den.blocks)
    C.install(den, parts)
    den.gp_c_forward, den.gp_c_step, den.gp_c_glimpse = den.forward, den.step, den.glimpse_step   # C's own read (parity)
    nh, hd = W.RD['heads'], W.RD['head_dim']
    stash.setdefault('noise', torch.Generator(device=DEV))
    tables = {}
    member = GR.groups('block', parts)                                   # [12, 91]
    tok_of, chunk_of = chunk_tables()
    stash.update(member=member, tok_of=tok_of)

    def groups_for(nq):
        key = (nq, bool(stash.get('force_one_group')))
        if key in tables:
            return tables[key]
        m = member if (nq == GR.NQ and not key[1]) else torch.ones(1, nq, dtype=torch.bool, device=DEV)
        size = m.sum(1)
        gq = torch.full((len(m), int(size.max())), -1, dtype=torch.long, device=DEV)
        for g in range(len(m)):
            idx = torch.nonzero(m[g])[:, 0]
            gq[g, :len(idx)] = idx
        slot = torch.zeros(nq, 2, dtype=torch.long, device=DEV)          # each query's (group, position)
        for g in range(len(m)):
            for j, q in enumerate(gq[g][gq[g] >= 0].tolist()):
                slot[q] = torch.tensor([g, j])
        tables[key] = (m, gq, slot)
        return tables[key]

    def query(tok, xq, indices):
        q = den.mem_q(tok).unflatten(-1, (nh, hd))
        with torch.autocast(device_type=tok.device.type, enabled=False):
            psi = F.pad(den.mem_psi[:N], (0, 0, 0, 1))
            pq = den.mem_rel(xq.float()[..., None, :] + psi[indices])
            A, B = den.mem_place.unbind(1)
            cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
            qt = den.history_family[indices]
            Qp = torch.cat([A * cq + B * sq, A * sq - B * cq], -1) * (qt == 0)[..., None, None]
        screen = den.history_screen.weight
        qs = screen[indices] * (qt == 1)[..., None]
        qkind = den.history_kind[qt]
        qextra = torch.cat([qs, qkind, torch.ones_like(qkind[..., :1])], -1)
        return torch.cat([q / math.sqrt(hd), Qp.to(q.dtype), qextra[..., None, :].expand(*qextra.shape[:-1], nh, -1).to(q.dtype)], -1)

    def keys(content, fth, facts, belief, age, cell, tokok, dtype):
        """Keys and values of arbitrary stored tokens, as cache_free.read builds them: content [..., F, T, C], fth
        [..., F, PH], facts [..., F, NF], age [..., F], cell [..., F, T] (stored token index, N = lighting), tokok
        [..., F, T]; belief [b, t, Bd] with content's leading [b, t]."""
        a = age_features(age.float())
        tm = den.history_time(a).unflatten(-1, (nh, 2 * hd + 1))
        tk, tv, tb = tm.split((hd, hd, 1), -1)
        kk, vv = den.mem_kv(content.to(dtype)).unflatten(-1, (2, nh, hd)).unbind(-3)
        kk = kk + tk[..., None, :, :]; vv = vv + tv[..., None, :, :]
        cl = cell.clamp(min=0)
        fam = den.history_family[cl]
        with torch.autocast(device_type=content.device.type, enabled=False):
            psi = F.pad(den.mem_psi[:N], (0, 0, 0, 1))
            pk = den.mem_rel(fth.float()[..., None, :] + psi[cl])
            Kp = torch.cat([pk.cos(), pk.sin()], -1) * (fam == 0)[..., None]
        screen = den.history_screen.weight
        ks = screen[cl] * (fam == 1)[..., None]
        kkind = F.one_hot(fam, 3).to(ks.dtype)
        lead = facts.shape[:2]
        score = den.mem_score(facts.reshape(*lead, -1, facts.shape[-1]), belief).reshape(facts.shape[:-1])
        bias = score[..., None, None] + tb.squeeze(-1)[..., None, :] - 1e4 * (~tokok)[..., None]
        kextra = torch.cat([ks, kkind], -1)
        K = torch.cat([kk, Kp[..., None, :].expand(*Kp.shape[:-1], nh, -1).to(kk.dtype),
                       kextra[..., None, :].expand(*kextra.shape[:-1], nh, -1).to(kk.dtype), bias[..., None].to(kk.dtype)], -1)
        return K, vv

    def read(tok, pin, indices):
        b, t, k, n = pin['kok'].shape
        nq = indices.shape[-1]
        Q = query(tok, pin['xq'], indices)                               # [b, t, nq, nh, E]
        cells = torch.arange(n, device=DEV).expand(b, t, k, n)
        Kr, Vr = keys(pin['content'], pin['fth'], pin['facts'], pin['belief'], pin['age'], cells, pin['kok'], tok.dtype)
        Kr, Vr = Kr.flatten(2, 3), Vr.flatten(2, 3)                       # [b, t, k n, nh, *]
        m, gq, slot = groups_for(nq)
        ng, gmax = gq.shape
        Qg = Q[:, :, gq.clamp(min=0)]                                    # [b, t, ng, gmax, nh, E]
        lr_ = torch.einsum('btgqhe,btmhe->btghqm', Qg, Kr)
        nk, nv = den.mem_null.reshape(2, nh, hd)
        ln = torch.einsum('btgqhd,hd->btghq', Qg[..., :hd], nk.to(Qg.dtype))[..., None]
        parts_, vals = [lr_], [Vr]
        if 'c_content' in pin:
            Kc, Vc = keys(pin['c_content'].flatten(2, 3), pin['c_fth'].flatten(2, 3), pin['c_facts'].flatten(2, 3), pin['belief'],
                          pin['c_age'].flatten(2, 3), pin['c_cell'].flatten(2, 3), pin['c_tokok'].flatten(2, 3), tok.dtype)
            Kc = Kc.unflatten(2, (ng, POOL)).flatten(3, 4)               # [b, t, ng, POOL 9, nh, E]
            Vc = Vc.unflatten(2, (ng, POOL)).flatten(3, 4)
            lc = torch.einsum('btgqhe,btgmhe->btghqm', Qg, Kc)           # [b, t, ng, nh, gmax, POOL 9]
            with torch.autocast(device_type=tok.device.type, enabled=False):
                tv_ = pin['c_tokok'].float()                             # [b, t, ng, POOL, 9]
                qv = (gq >= 0).float()                                   # [ng, gmax]
                l5 = lc.float().unflatten(-1, (POOL, 9))
                s = (l5 * tv_[:, :, :, None, None]).sum(-1) / tv_.sum(-1).clamp_min(1)[:, :, :, None, None]
                s = (s * qv[None, None, :, None, :, None]).sum(4) / qv.sum(-1)[None, None, :, None, None]
                s = s.mean(3)                                            # [b, t, ng, POOL] pooled logit
                ok = pin['c_ok']
                if den.training:
                    cnt = ok.float().sum(-1, keepdim=True).clamp_min(1)
                    mu = (s * ok).sum(-1, keepdim=True) / cnt
                    sd = ((((s - mu) * ok).square().sum(-1, keepdim=True) / cnt) + 1e-6).sqrt()   # eps inside: finite gradient
                    z = ((s - mu) / sd).masked_fill(~ok, -1e4)
                    mh = ((pin['c_gumbel'] + KAPPA * z[:, :, :, None]) / TAU).softmax(-1).amax(3)   # [b, t, ng, POOL]
                    logm = mh.clamp_min(1e-12).log().masked_fill(~ok, -torch.inf)
                elif stash.get('keep_all'):                              # parity: every candidate, mask 1
                    logm = torch.zeros_like(s).masked_fill(~ok, -torch.inf)
                else:
                    if stash.get('keep_mode') != 'random':
                        rank = s
                    else:                                                # deterministic per candidate (the audit's paths agree)
                        h_ = pin['c_age'].float() * 12.9898 + pin['c_cell'][..., 0].float() * 78.233 + pin['c_fth'][..., 0].float() * 3.7
                        rank = (torch.sin(h_) * 43758.5453).frac()
                    top = rank.masked_fill(~ok, -torch.inf).topk(min(KEEP, POOL), -1).indices
                    keep = torch.zeros_like(ok).scatter_(-1, top, True) & ok
                    logm = torch.zeros_like(s).masked_fill(~keep, -torch.inf)
                if stash.get('detach_logm'):                             # smoke: the selection path's own gradient
                    logm = logm.detach()
                if stash.get('grad_probe') and logm.requires_grad:
                    logm.register_hook(lambda g_: stash.setdefault('logm_grad', []).append(float(g_.nan_to_num(0.).abs().sum())))
                stash['s'] = s.detach(); stash['logm'] = logm.detach()
            lc = lc + logm.repeat_interleave(9, -1)[:, :, :, None, None].to(lc.dtype)
            parts_.append(lc); vals.append(Vc)
        logits = torch.cat(parts_ + [ln], -1)
        with torch.autocast(device_type=tok.device.type, enabled=False):
            att = logits.float().softmax(-1)
        nr = lr_.shape[-1]
        o = torch.einsum('btghqm,btmhd->btgqhd', att[..., :nr].to(Vr.dtype), Vr)
        if len(vals) > 1:
            o = o + torch.einsum('btghqm,btgmhd->btgqhd', att[..., nr:-1].to(Vc.dtype), Vc)
        o = o + att[..., -1].permute(0, 1, 2, 4, 3)[..., None].to(o.dtype) * nv.to(o.dtype)
        o = o[:, :, slot[:, 0], slot[:, 1]]                              # [b, t, nq, nh, hd]
        return den.mem_out(o.reshape(b, t, nq, -1).to(tok.dtype)).to(tok.dtype)

    def pin_for(x):
        pin = den.place_input
        if pin is not None and len(pin['content']) != len(x):
            pin = den.place_sub
        return pin

    def decorate(tok, idx):
        pin = pin_for(tok)
        if pin is None:
            return tok
        values = []
        for a in range(0, tok.shape[1], TILE):
            pp = {k: v[:, a:a + TILE] for k, v in pin.items()}
            x, i = tok[:, a:a + TILE], idx[:, a:a + TILE]
            sel = stash.get('selector')
            if sel is not None:
                pp = sel.expand(x, pp, i)
            values.append(torch.utils.checkpoint.checkpoint(read, x, pp, i, use_reentrant=False) if torch.is_grad_enabled() else read(x, pp, i))
            dg = stash.get('diag')
            if dg is not None and 'diag_last' in stash and i.shape[-1] == GR.NQ:
                last = stash.pop('diag_last')
                keep = torch.isfinite(stash['logm']).reshape(last['ok'].shape) & last['ok']
                for key in ('own', 'unseen'):
                    dg[key] = dg.get(key, 0) + int((last[key] & keep)[:, :9].sum())
                dg['kept_map'] = dg.get('kept_map', 0) + int(keep[:, :9].sum())
                dg['pool_own'] = dg.get('pool_own', 0) + int((last['own'] & last['ok'])[:, :9].sum())
                dg['pool_unseen'] = dg.get('pool_unseen', 0) + int((last['unseen'] & last['ok'])[:, :9].sum())
                dg['pool_map'] = dg.get('pool_map', 0) + int(last['ok'][:, :9].sum())
                ages = last['age'][keep]
                dg['age_sum'] = dg.get('age_sum', 0.) + float(ages.sum()); dg['kept'] = dg.get('kept', 0) + int(keep.sum())
                dg['young8'] = dg.get('young8', 0) + int((ages <= 8).sum())
                hist = dg.setdefault('age_hist', [0] * 8)
                for j, (lo, hi) in enumerate(((3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 10 ** 9))):
                    hist[j] += int(((ages >= lo) & (ages <= hi)).sum())
                need = last['gw_unseen'][:, :9]                          # map groups with a cell the recent frames miss
                dg['groups_needing'] = dg.get('groups_needing', 0) + int(need.sum())
                dg['groups_needing_served'] = dg.get('groups_needing_served', 0) + int((need & (last['unseen'] & keep)[:, :9].any(-1)).sum())
        return tok + torch.cat(values, 1)

    def embed(x, memory, fix):
        tok, ang = M.Denoiser.embed(den, x, memory, fix)
        bt = tok.shape[:2]
        idx = torch.cat([torch.arange(N, device=tok.device).expand(*bt, -1), M.window(fix),
                         torch.full((*bt, 1), C.LIGHT, dtype=torch.long, device=tok.device)], -1)
        z = decorate(tok[:, :, :N + G + 1], idx)
        return torch.cat([z, tok[:, :, N + G + 1:]], 2), ang

    def spatial_stack(tok, c, ang, keep=None):
        for was_temporal, block in zip(old_layers, den.blocks):
            phase = torch.zeros_like(ang) if was_temporal else ang
            if den.checkpoint and den.training and keep is None:
                tok = torch.utils.checkpoint.checkpoint(lambda z, layer=block, p=phase: layer(z, c, p, None, None, den.phys)[0], tok, use_reentrant=False)
                kv = None
            else:
                tok, kv = block(tok, c, phase, None, None, den.phys)
            if keep is not None:
                keep.append(kv)
        return tok

    def forward(x, code, pa, memory, fix, episode, valid):
        tok, ang = embed(x, memory, fix)
        c = den.conds(code, pa)
        return den.head(spatial_stack(tok, c, ang), c)

    def step(x, code, pa, memory, fix, cache, keep=None):
        tok, ang = embed(x, memory, fix)
        c = den.conds(code, pa)
        return den.head(spatial_stack(tok, c, ang, keep), c), []

    def glimpse_step(g, code, pa, fix, cache, kept):
        cells = M.window(fix)
        tok = decorate(den.inp[1](g) + den.pos[cells] + den.kind[1], cells)
        ang = torch.cat([(cells % M.GRID)[..., None] * den.f_space, (cells // M.GRID)[..., None] * den.f_space], -1)
        c = den.cond(code, pa)
        for was_temporal, block, kv in zip(old_layers, den.blocks, kept):
            tok = block(tok, c, torch.zeros_like(ang) if was_temporal else ang, pkv=kv)[0]
        shift, scale = den.final_mod(F.silu(c)).unsqueeze(2).chunk(2, -1)
        return den.out[1](den.final_norm(tok) * (1 + scale) + shift)
    den.forward, den.step, den.glimpse_step = forward, step, glimpse_step
    den.gp_read = read


class Selector:
    """Each group's POOL candidate chunks by the read's pooled logit, over every stored frame before t - 2 (no
    gradient; the same terms as the read's logit, averaged over the chunk's tokens, the group's queries and the heads)."""

    def __init__(self, den, parts, stash):
        self.den, self.stash = den, stash
        self.tok_of, self.chunk_of = chunk_tables()

    @torch.no_grad()
    def expand(self, x, pin, idx):
        den, mem, st = self.den, self.stash['mem'], self.stash
        nh, hd = W.RD['heads'], W.RD['head_dim']
        b, t, nq = idx.shape
        R = b * t
        flat = {k: v.reshape(R, *v.shape[2:]) for k, v in pin.items()}
        lane, tq = flat['lane'], flat['tq']
        gen, snap, ns = st['gen'], st.get('snap_gen', {}), st.get('n_streams')
        gp = flat['gen'].tolist()
        cur = [gen.get(int(l), 0) for l in lane.tolist()]
        use_snap = torch.tensor([ns is not None and g_ != c_ and snap.get(int(l), -1) == g_ for l, g_, c_ in zip(lane.tolist(), gp, cur)], device=DEV)
        okrow = torch.tensor([g_ == c_ for g_, c_ in zip(gp, cur)], device=DEV) | use_snap
        if bool(use_snap.any()):                                         # rows of an episode that ended in this chunk
            lane = torch.where(use_snap, lane + ns, lane)
        member = st['member'] if nq == GR.NQ else torch.ones(1, nq, dtype=torch.bool, device=DEV)
        ng = len(member)
        mf = member.float() / member.sum(1, keepdim=True)
        Fm = max(int(tq.max()) - 2, 1)
        fr = torch.arange(Fm, device=DEV)
        cand = (fr[None] < (tq[:, None] - 2)) & mem.wm[lane, :Fm].any(-1) & okrow[:, None] & (tq[:, None] > 2)
        # the group-mean query parts (the pooled score is linear in them)
        q = den.mem_q(x).unflatten(-1, (nh, hd)).reshape(R, nq, nh, hd).float()
        qi = idx.reshape(R, nq)
        with torch.autocast(device_type='cuda', enabled=False):
            psi = F.pad(den.mem_psi[:N], (0, 0, 0, 1)).float()
            A, B = den.mem_place.float().unbind(1)
            pq = den.mem_rel(flat['xq'].float()[:, None] + psi[qi])
            cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
            qt = den.history_family[qi]
            Qp = torch.cat([A * cq + B * sq, A * sq - B * cq], -1) * (qt == 0)[..., None, None]
            screen = den.history_screen.weight.float()
            qs = screen[qi] * (qt == 1)[..., None]
            qk = den.history_kind.float()[qt]
            gq_, gQp, gqs, gqk = (torch.einsum('gq,rq...->rg...', mf, v_) for v_ in (q, Qp, qs, qk))
            # the chunks' mean key constants (all tokens counted, routed.py's convention)
            oh = F.one_hot(self.chunk_of, NCH).float()                   # [N + 1, NCH]
            cnt = oh.sum(0)
            fam = den.history_family
            c_ = den.mem_rel(psi)
            wf = (fam == 0).float()[:, None, None] * oh[:, :, None] / cnt[None, :, None]
            Cb, Sb = (c_.cos()[:, None] * wf).sum(0), (c_.sin()[:, None] * wf).sum(0)      # [NCH, PH]
            ksr = torch.einsum('nw,nc->cw', screen * (fam == 1).float()[:, None], oh) / cnt[:, None]
            kind = torch.einsum('nk,nc->ck', F.one_hot(fam, 3).float(), oh) / cnt[:, None]
            extra = torch.einsum('rgw,cw->rgc', gqs, ksr) + torch.einsum('rgk,ck->rgc', gqk, kind)   # [R, ng, NCH]
            facts, _ = mem.facts(lane, tq, flat['xq'].float(), max(Fm, 1))
            facts = facts[:, :Fm]
            score = den.mem_score(facts[:, None].float(), flat['belief'][:, None].float())[:, 0].float()   # [R, Fm]
            age = (tq[:, None] - fr[None]).clamp_min(0).float()
            tm = den.history_time(age_features(age)).unflatten(-1, (nh, 2 * hd + 1)).float()
            tk, tb = tm[..., :hd], tm[..., -1]                          # [R, Fm, nh, hd], [R, Fm, nh]
            S = torch.full((R, ng, Fm, NCH), -torch.inf, device=DEV)
            kc = st.setdefault('kcache', {})
            lanes, inv = lane.unique(return_inverse=True)
            for li, l in enumerate(lanes.tolist()):
                rows = torch.nonzero(inv == li)[:, 0]
                have = kc.get(l, torch.zeros(0, NCH, nh, hd, device=DEV))
                ks_ = [have]
                for a in range(len(have), Fm, 256):
                    ids = fr[a:a + 256][None]
                    content, _, _ = RT.payload(mem, torch.tensor([l], device=DEV), ids, torch.ones_like(ids, dtype=torch.bool))
                    kk = den.mem_kv(content.float()).unflatten(-1, (2, nh, hd))[..., 0, :, :].float()
                    ks_.append(torch.einsum('bsnhd,nc->bschd', kk, oh)[0] / cnt[:, None, None])
                kc[l] = torch.cat(ks_, 0)
                kch = kc[l][:Fm]                                         # [Fm, NCH, nh, hd]
                a_ = den.mem_rel(mem.TH[l, :Fm].float())
                Kp = torch.cat([a_.cos()[:, None] * Cb - a_.sin()[:, None] * Sb, a_.sin()[:, None] * Cb + a_.cos()[:, None] * Sb], -1)
                lg = torch.einsum('rghd,fchd->rgfc', gq_[rows], kch) / math.sqrt(hd) / nh \
                    + (torch.einsum('rghd,rfhd->rgf', gq_[rows], tk[rows]) / math.sqrt(hd) / nh)[..., None] \
                    + torch.einsum('rghp,fcp->rgfc', gQp[rows], Kp) / nh \
                    + extra[rows][:, :, None] + (score[rows] + tb[rows].mean(-1))[:, None, :, None]
                S[rows] = lg
            if st.get('pool_mode') == 'random':                          # dissection: 20 random eligible chunks, hashed
                hf = (fr[None, None, :, None].float() * 12.9898 + torch.arange(NCH, device=DEV)[None, None, None].float() * 78.233
                      + tq[:, None, None, None].float() * 3.7 + lane[:, None, None, None].float() * 1.3
                      + (torch.arange(ng, device=DEV) if nq == GR.NQ else torch.tensor([10], device=DEV))[None, :, None, None] * 0.7)   # the glimpse group's id in both paths
                S = (torch.sin(hf) * 43758.5453).frac().masked_fill(~torch.isfinite(S), -torch.inf)
            S = S.masked_fill(~cand[:, None, :, None], -torch.inf).flatten(2)
            val, top = S.topk(min(POOL, S.shape[-1]), -1)                # [R, ng, POOL]
            if top.shape[-1] < POOL:
                top = F.pad(top, (0, POOL - top.shape[-1])); val = F.pad(val, (0, POOL - val.shape[-1]), value=-torch.inf)
        okc = torch.isfinite(val)
        frame, chunk = top // NCH, top % NCH
        frame = torch.where(okc, frame, 0)
        content, fth, kok = RT.payload(mem, lane, frame.flatten(1), okc.flatten(1))   # [R, ng POOL, n, C]
        tok_ = self.tok_of[chunk.flatten(1)]                             # [R, ng POOL, 9]
        tc = tok_.clamp(min=0)
        c_content = content.gather(2, tc[..., None].expand(-1, -1, -1, content.shape[-1]))
        c_tokok = kok.gather(2, tc) & (tok_ >= 0)
        c_facts = facts.gather(1, frame.flatten(1).clamp(max=Fm - 1)[..., None].expand(-1, -1, facts.shape[-1]))
        out = dict(pin)
        for key in ('lane', 'tq', 'gen'):
            out.pop(key, None)
        gum = -torch.log(-torch.log(torch.rand(R, ng, KEEP, POOL, device=DEV, generator=st['noise']).clamp(1e-9, 1 - 1e-9)))
        new = {'c_content': c_content.unflatten(1, (ng, POOL)), 'c_fth': fth.unflatten(1, (ng, POOL)),
               'c_facts': c_facts.float().unflatten(1, (ng, POOL)), 'c_age': (tq[:, None] - frame.flatten(1)).clamp_min(0).unflatten(1, (ng, POOL)),
               'c_cell': tok_.unflatten(1, (ng, POOL)), 'c_tokok': c_tokok.unflatten(1, (ng, POOL)), 'c_ok': okc, 'c_gumbel': gum}
        out.update({k: v.reshape(b, t, *v.shape[1:]) for k, v in new.items()})
        if st.get('diag') is not None and nq == GR.NQ:                    # evaluation: what each candidate shows
            rel = FR.relations(mem.p)
            dx = mem.dec(flat['xq'].float())[:, None] - mem.dec(mem.TH[lane[:, None], frame.flatten(1)])
            qq = (dx / C.PL.WIDTH).round().long() - rel['lo']
            inside = (qq >= 0).all(-1) & (qq < rel['span']).all(-1)
            rw = rel['lut'][torch.minimum(qq.clamp_min(0), rel['span'] - 1)[..., 0], torch.minimum(qq.clamp_min(0), rel['span'] - 1)[..., 1]]
            cm = rel['cmap'][rw.clamp_min(0)].masked_fill(~(inside & (rw >= 0) & okc.flatten(1))[..., None], -1)   # [R, ngP, NCELL]
            shown = torch.zeros(R, ng * POOL, rel['nW'] + 1, dtype=torch.bool, device=DEV)
            screen_tok = (tok_ >= 0) & (tok_ < cm.shape[-1])                # the lighting token shows no place
            vis = cm.gather(2, tok_.clamp(min=0, max=cm.shape[-1] - 1)).masked_fill(~screen_tok, -1)   # drawn world cell each token shows
            shown.scatter_(2, torch.where(vis >= 0, vis, rel['nW']), True)
            shown = shown[..., :rel['nW']].unflatten(1, (ng, POOL))     # [R, ng, POOL, nW]
            gw = member[:, rel['cells']]                                 # [ng, nW] the group's world cells
            cov, _ = GR.SD.cover_of(mem, lane, tq, flat['xq'].float(), max(int(tq.max()), 1))
            Fm2 = cov.shape[1]
            ri = torch.arange(R, device=DEV)
            rec = torch.zeros(R, rel['nW'], dtype=torch.bool, device=DEV)
            for lag in (1, 2):
                tt = (tq - lag).clamp(min=0, max=Fm2 - 1)
                rec |= cov[ri, tt] & (tq >= lag)[:, None]
            st['diag_last'] = {'own': (shown & gw[None, :, None]).any(-1), 'unseen': (shown & gw[None, :, None] & ~rec[:, None, None]).any(-1),
                               'age': (tq[:, None, None] - frame).float(), 'ok': okc, 'gw_unseen': (gw[None] & ~rec[:, None]).any(-1)}
        log = st.setdefault('sel', {'rows': 0, 'fallback': 0, 'age_sum': 0., 'n': 0, 'young8': 0, 'union': 0})
        log['rows'] += R; log['fallback'] += int((~okrow).sum()); log['union'] += int(use_snap.sum())
        ages = (tq[:, None, None] - frame)[okc].float()
        log['age_sum'] += float(ages.sum()); log['n'] += int(okc.sum()); log['young8'] += int((ages <= 8).sum())
        return out


def extend_pins(stash):
    """The fetch carries lane, time and the store generation (routed.patch's), with 2 frames (the recent guarantee)."""
    gen = stash.setdefault('gen', {})
    C.extend_pin()
    inner = FR.empty_pin
    def empty_pin(shape, k, nw, bd, dev=DEV):
        p = inner(shape, k, nw, bd, dev)
        for key in ('lane', 'tq', 'gen'):
            p[key] = torch.zeros(shape, dtype=torch.long, device=dev)
        return p
    FR.empty_pin = empty_pin

    def fetcher(mem, reserve=2, strategy='entering', total=2):
        fetch = C.fetcher(mem, reserve, strategy, total)
        stash['mem'] = mem
        if not hasattr(mem, 'gp_reset'):
            reset = mem.reset
            ns = stash.get('n_streams')
            def counted(lanes):
                for l in list(lanes):
                    l = int(l)
                    if ns is not None:                                   # keep the ending episode in the spare lane
                        for T in (mem.TH, mem.unc, mem.vkey, mem.wm, mem.dream, mem.tok, mem.light, mem.g, mem.win, mem.n):
                            T[l + ns] = T[l]
                        stash.setdefault('snap_gen', {})[l] = gen.get(l, 0)
                    gen[l] = gen.get(l, 0) + 1
                return reset(lanes)
            mem.reset = mem.gp_reset = counted
        @torch.no_grad()
        def wrapped(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
            stash['kcache'] = {}
            p = fetch(score, b, t, xq, belief, k, explore, g, unc_now)
            p['lane'], p['tq'] = b.clone(), t.clone()
            p['gen'] = torch.tensor([gen.get(int(l), 0) for l in b.tolist()], device=DEV)
            return p
        return wrapped
    return fetcher, inner


def build(saved, cfg, scratch):
    """P1.5's full training state (training_perf.initialize) with the frame read, C and this read installed."""
    streams_cls, TP.D.Streams = TP.D.Streams, PR.PosStreams              # the same draws, with episode index and time
    try:
        model, opt, stream, ctrl, carry, cache, record, micro = TP.initialize(saved, cfg, scratch, 'native', 64)
    finally:
        TP.D.Streams = streams_cls
    den = model.denoiser
    parts = PL.load()
    Bd = W.belief_dim(cfg)
    before = {id(p) for p in model.parameters()}
    W.install(den, parts, Bd)
    stash = {}
    install(den, parts, stash)
    new = [p for p in model.parameters() if id(p) not in before]
    for g in opt.param_groups:
        g['continued'] = True
    opt.add_param_group({'params': new, 'lr': 0.0, 'lr_scale': 1.0, 'weight_decay': NEW_DECAY, 'continued': False})
    for p in model.parameters():
        p.requires_grad_(True)
    return model, opt, stream, ctrl, carry, cache, record, micro, parts, stash, new


def train(updates=1000, smoke=False):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    saved = torch.load(TP.RUN / 'ckpt_10.pt', map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    with tempfile.TemporaryDirectory(prefix='gumbel-patch-', dir=str(OUT)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, parts, stash, new = build(saved, cfg, scratch)
        den = model.denoiser
        d, P = cfg['data'], cfg['data']['context_prefix']
        Bd = W.belief_dim(cfg)
        fetcher, inner = extend_pins(stash)
        eps = D.load_split(cfg)['train']
        spos, start = PR.label_positions(eps)
        sb = FR.ChunkMemory(parts, d['streams'], eps, spos, start, Bd)
        sb.mem = FR.FrameMemory(parts, 2 * d['streams'], sb.C)          # lanes n..2n-1 keep the episode a lane just ended
        stash['n_streams'] = d['streams']
        sb.K = 2
        sb.cache = FR.empty_pin((d['streams'], 16), 2, N + 1, Bd)
        sb.mem.fetch = fetcher(sb.mem, 2, total=2)
        stash['selector'] = Selector(den, parts, stash)
        stash['grad_probe'] = smoke
        gen = torch.Generator(device=DEV)
        rows_all = np.array_split(np.arange(d['streams']), micro)
        base = saved['state']['update']
        world_seed = saved['world_seed']
        calib = parts['calib']
        log, t0 = [], time.time()
        print('optimizer', [(g['lr'], g['weight_decay'], len(g['params']), g['continued']) for g in opt.param_groups],
              'new params', sum(p.numel() for p in new), flush=True)
        for u in range(1, updates + 1):
            update = base + u
            chunk = stream.next(64)
            ctrl.prepare(chunk, stream)
            with torch.no_grad(), TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk['frames'], device=DEV), torch.as_tensor(chunk['fixation'], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d['streams']), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(update)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=2, explore=0)
            del Pc, bel
            if u % 100 == 0:
                sb.flush_calibration(calib); calib.fit()
            for g in opt.param_groups:
                if not g['continued']:
                    g['lr'] = NEW_LR * min(1.0, u / WARMUP)
            stash['noise'].manual_seed(7 * update + 1)
            stash['sel'] = {'rows': 0, 'fallback': 0, 'age_sum': 0., 'n': 0, 'young8': 0, 'union': 0}
            boot = TR.bootstrap_rows(cfg, world_seed, update)
            fw = np.random.default_rng([cfg['heads']['forecast']['seed'], world_seed, update]).integers(49, size=(d['streams'], 64))
            opt.zero_grad(set_to_none=True)
            logs = []
            for rows in rows_all:
                den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV)); den.motion_input = motion[rows]
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None,
                                                                cfg, boot[rows], update, fw[rows], record[rows], TR.gaze_rows(ctrl, rows, 64))
                ((model.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                logs.append({k: float(v.detach()) for k, v in terms.items()})
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip'], error_if_nonfinite=True))
            opt.step()
            ctrl.learn(int(chunk['valid'][:, P:].sum()))
            den.place_input = den.place_sub = None; den.motion_input = None
            if u == 1 or u % 10 == 0 or u == updates:
                sel = stash['sel']
                rec = {'update': u, 'grad_norm': gn, 'sigma': model.harmoniser.log_sigma.exp().tolist(),
                       **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},
                       'new_lr': next(g['lr'] for g in opt.param_groups if not g['continued']),
                       'pick_age_mean': sel['age_sum'] / max(sel['n'], 1), 'pick_share_age_le8': sel['young8'] / max(sel['n'], 1),
                       'fallback_rows': sel['fallback'] / max(sel['rows'], 1), 'snapshot_rows': sel['union'] / max(sel['rows'], 1), 'pool_filled': sel['n'] / max(sel['rows'] * POOL * GR.groups('block', parts).shape[0], 1),
                       'score_std_in_pool': float(stash['s'].std(-1).mean()) if 's' in stash else None,
                       'read_out_norm': float(den.mem_out.weight.norm()), 'null_key_norm': float(den.mem_null.norm()),
                       'sec_per_update': (time.time() - t0) / u, 'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
                log.append(rec)
                print(json.dumps(rec), flush=True)
                (OUT / 'train_log.json').write_text(json.dumps(log, indent=1) + '\n')
            if smoke:
                sel_grad = {n_: float(p_.grad.norm()) for n_, p_ in den.named_parameters() if p_.grad is not None and n_.split('.')[0] in ('mem_score', 'mem_q', 'mem_kv', 'mem_rel', 'history_time')}
                print('smoke', u, 'logm grad sums', stash.pop('logm_grad', [])[:6], 'read grads', {k_: round(v_, 6) for k_, v_ in list(sel_grad.items())[:8]}, flush=True)
                continue
            if u in SAVES or u == updates:
                torch.save({'model': model.state_dict(), 'update': u, 'calib': calib.state()}, OUT / f'model_{u}.pt')
        FR.empty_pin = inner


def patched_load(stash, weights, selector_on):
    """cache_free.load's replacement for the audit: parity (weights = C-800's read state, on cache_free's own start) or
    a trained checkpoint of this run (the whole model)."""
    def load(arm='c', path=None):
        if weights is None or 'reserved_control' in str(weights):     # C-800: score-split world + C + this read
            torch.manual_seed(61129)
            model, cfg, parts = C.U.load('native')
            install(model.denoiser, parts, stash)
            C.extend_pin()
            model.denoiser.load_state_dict(torch.load(GR.WEIGHTS, map_location=DEV, weights_only=False)['read'])
        else:
            saved = torch.load(TP.RUN / 'ckpt_10.pt', map_location='cpu', weights_only=False)
            cfg = saved['cfg']
            model = M.M0(cfg).to(DEV)
            model.load_state_dict(saved['model'])
            parts = PL.load()
            W.install(model.denoiser, parts, W.belief_dim(cfg))
            install(model.denoiser, parts, stash)
            C.extend_pin()
            st = torch.load(weights, map_location=DEV, weights_only=False)
            model.load_state_dict(st['model'])
            parts['calib'].load(st['calib'])
        model.eval()
        for prm in model.parameters():
            prm.requires_grad_(False)
        den = model.denoiser
        if selector_on:
            stash['selector'] = Selector(den, parts, stash)
        forward = den.forward
        def no_trace(*a, **kw):                                          # the audit's trace assumes C's read
            den.history_trace = None
            return forward(*a, **kw)
        den.forward = no_trace
        stash['den'] = den
        return model, cfg, parts
    return load


def audit_patch(stash, weights, selector_on):
    """The audit's fetch carries lane / time / generation; loading builds this read."""
    gen = stash.setdefault('gen', {})
    fetcher0, load0, ext0, pin0 = C.fetcher, C.load, C.extend_pin, FR.empty_pin
    def extend_pin():
        ext0()
        inner = FR.empty_pin
        def empty_pin(shape, k, nw, bd, dev=DEV):
            p = inner(shape, k, nw, bd, dev)
            for key in ('lane', 'tq', 'gen'):
                p[key] = torch.zeros(shape, dtype=torch.long, device=dev)
            return p
        FR.empty_pin = empty_pin
    def fetcher(mem, reserve=C.RECENT, strategy='entering', total=C.RECENT + C.OLD):
        fetch = fetcher0(mem, reserve, strategy, total)
        stash['mem'] = mem
        if not hasattr(mem, 'gp_reset'):
            reset = mem.reset
            def counted(lanes):
                for l in list(lanes):
                    gen[int(l)] = gen.get(int(l), 0) + 1
                return reset(lanes)
            mem.reset = mem.gp_reset = counted
        @torch.no_grad()
        def wrapped(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
            stash['kcache'] = {}
            p = fetch(score, b, t, xq, belief, k, explore, g, unc_now)
            p['lane'], p['tq'] = b.clone(), t.clone()
            p['gen'] = torch.tensor([gen.get(int(l), 0) for l in b.tolist()], device=DEV)
            return p
        return wrapped
    C.fetcher, C.load, C.extend_pin = fetcher, patched_load(stash, weights, selector_on), extend_pin
    def undo():
        C.fetcher, C.load, C.extend_pin, FR.empty_pin = fetcher0, load0, ext0, pin0
    return undo


def parity():
    """This read against cache_free's read on C-800's weights and the audit's own requests: (A) the 2+2 pin read whole
    as recent frames; (B) the 2 recent frames + the 2 entering frames' 20 chunks as candidates, every one kept."""
    stash = {}
    undo = audit_patch(stash, GR.WEIGHTS, False)
    res = {'A': 0., 'B': 0., 'scale': 0., 'n': 0}
    load_p = C.load
    def load(arm='c', path=None):
        model, cfg, parts = load_p(arm, path)
        den = stash['den']
        mine = den.forward
        den.step, den.glimpse_step = den.gp_c_step, den.gp_c_glimpse     # the audit's own streaming checks: C's read
        tok_of, _ = chunk_tables()
        @torch.no_grad()
        def compare(x, code, pa, memory, fix, episode, valid):
            pin = den.place_input
            out_c = den.gp_c_forward(x, code, pa, memory, fix, episode, valid)
            if res['n'] < 40:
                ctx = torch.autocast(device_type='cuda', enabled=False)  # fp32: numerics apart, the two reads must agree
                ctx.__enter__()
                out_c32 = den.gp_c_forward(x, code, pa, memory, fix, episode, valid)
                stash['selector'] = None
                out_a = mine(x, code, pa, memory, fix, episode, valid)
                k = pin['kok'].shape[2]
                if k >= 4:                                               # B: frames 2-3 as candidates
                    two = {kk: (v[:, :, :2] if (v.ndim >= 3 and v.shape[2] == k and kk not in ('xq', 'belief', 'memcell')) else v) for kk, v in pin.items()}
                    b_, t_ = pin['kok'].shape[:2]
                    fr = torch.tensor([2] * NCH + [3] * NCH, device=DEV)
                    ch = torch.arange(NCH, device=DEV).repeat(2)
                    tk_ = tok_of[ch]; tc = tk_.clamp(min=0)
                    con = pin['content'][:, :, fr]                       # [b, t, 20, n, C]
                    two['c_content'] = con.gather(3, tc[None, None, :, :, None].expand(b_, t_, -1, -1, con.shape[-1]))[:, :, None]
                    two['c_fth'] = pin['fth'][:, :, fr][:, :, None]
                    two['c_facts'] = pin['facts'][:, :, fr][:, :, None]
                    two['c_age'] = pin['age'][:, :, fr][:, :, None]
                    two['c_cell'] = tk_[None, None, None].expand(b_, t_, 1, -1, -1)
                    two['c_tokok'] = (pin['kok'][:, :, fr].gather(3, tc[None, None].expand(b_, t_, -1, -1)) & (tk_ >= 0))[:, :, None]
                    two['c_ok'] = pin['fok'][:, :, fr][:, :, None]
                    two['c_gumbel'] = torch.zeros(b_, t_, 1, KEEP, POOL, device=DEV)
                    # every query in one group, so the 20 chunks of frames 2-3 serve every query
                    stash['force_one_group'] = True; stash['keep_all'] = True
                    den.place_input = two
                    out_b = mine(x, code, pa, memory, fix, episode, valid)
                    den.place_input = pin
                    stash['force_one_group'] = False; stash['keep_all'] = False
                    res['B'] = max(res['B'], max(float((a[:, -1].float() - c[:, -1].float()).abs().max()) for a, c in zip(out_b, out_c32)))
                res['A'] = max(res['A'], max(float((a[:, -1].float() - c[:, -1].float()).abs().max()) for a, c in zip(out_a, out_c32)))
                res['scale'] = max(res['scale'], max(float(c[:, -1].float().abs().max()) for c in out_c32))
                res['n'] += 1
                ctx.__exit__(None, None, None)
            return out_c
        den.forward = compare
        return model, cfg, parts
    C.load = load
    try:
        GR.A.audit('c', GR.WEIGHTS, 'gumbel_parity', chunks=3, reserve=2, strategy='entering', total=4)
    finally:
        undo()
    print('parity (max abs output difference, target frame)', json.dumps(res), flush=True)
    (OUT / 'parity.json').write_text(json.dumps(res, indent=1) + '\n')


def evaluate(ckpt, mode):
    """The DEV audit (granularity's requests, noise and levels) with this run's weights: the learned retrieval (2 recent
    + each group's top 5) or the 2+2 rule read whole."""
    stash = {'diag': {} if mode != 'rule' else None, 'keep_mode': 'random' if mode == 'random_keep' else 'top',
             'pool_mode': 'random' if mode == 'random_pool' else 'top', 'keep_all': mode == 'pool_all'}
    stash['noise'] = torch.Generator(device=DEV); stash['noise'].manual_seed(112807)
    undo = audit_patch(stash, OUT / ckpt, mode != 'rule')
    label = f'gp_{ckpt.removesuffix(".pt")}_{mode}'
    try:
        GR.A.audit('c', OUT / ckpt, label, reserve=2, strategy='entering', total=4 if mode == 'rule' else 2)
    finally:
        undo()
    if stash.get('diag'):
        (C.OUT / f'{label}_picks.json').write_text(json.dumps(stash['diag'], indent=1) + '\n')
        print('picks', json.dumps(stash['diag']), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'train':
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    elif mode == 'smoke':
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 4, smoke=True)
    elif mode == 'parity':
        parity()
    elif mode == 'eval':
        evaluate(sys.argv[2], sys.argv[3])
