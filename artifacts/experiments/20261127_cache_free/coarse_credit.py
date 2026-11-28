"""How would the coarse retrieval learn? (the user, 11-28: are shared projections enough, as in Mixture of Contexts, or
should the coarse read contribute to prediction, as in Native Sparse Attention; would Gumbel Reranking or CLaRa give
pooled-patch selection a cheap, meaningful gradient?)

Frozen C-800 control, granularity.py's requests, noise and levels. Base read: the rule (2 recent + 2 entering frames,
whole, the null), the regime the read was trained in. For a few map cells per request (owners: up to 2 history cells,
up to 2 others) and up to 24 candidate 3x3 patches of older stored frames each (8 the owner's dense read weights most,
8 showing its own place, 8 random), the ground truth is exact: the world's full loss when that one patch is added to
the owner's read, in fp32, every other query unchanged, against the base (benefit = base loss - loss with the patch).

What each learning signal says about each candidate's coarse score (higher = pushed up), from one fp32 backward of the
world's loss at the base:
    gumbel    Gumbel Reranking's masked attention: -dL/dm at m = 0 for the patch's soft mask (first-order effect of
              adding it), which needs the candidate's tokens in the read
    readlin   the exact read with the patch added, its output change dotted with dL/do (Codex's best cheap estimate)
    clara     CLaRa's straight-through credit: -sum over the owner's selected old patches (slots) of dL/d(slot keys,
              values) . (candidate keys, values), token-aligned within the patch
    nsa       Native Sparse Attention's coarse branch: -dL/d(coarse logit) of the patch, with a gated coarse attention
              over every older patch (mean-pooled keys and values) added to the read output (first order in the gate)
    moc_*     Mixture of Contexts: no gradient reaches the selection; the change of the patch's pooled score (owner query
              . mean patch key) after one step of the read's parameters on the world's loss (raw gradient / its sign)
    nsa_*     the same score change after one step on the coarse branch's own gradient (its keys start as copies)
References: pooled (the untrained pooled score itself) and full (the full-resolution patch score, logsumexp of the
owner's logits over the patch's tokens).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.coarse_credit run | report
"""
import inspect
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import audit as A
from . import cache_free as C
from . import granularity as G
from .cache_free import FR, DEV

SD = G.SD
LV = A.PA.LEVELS
OWN_HIST, OWN_OTHER, PER = 2, 2, 8
STEP = 1e-5
SIGNALS = ('gumbel', 'readlin', 'clara', 'nsa', 'moc_raw', 'moc_sign', 'nsa_raw', 'nsa_sign', 'pooled', 'full')
SLOT_KEYS = ('content', 'fth', 'facts', 'kok', 'frames', 'fok', 'age')
FIT = os.environ.get('CC_FIT') == '1'                                  # online fit of a learned coarse key (see Fitter)
DUMP = os.environ.get('CC_DUMP') == '1'                                # features for coarse_offline.py (run/coarse_dump.pt)
FITTERS = ('exact', 'gumbel', 'clara', 'nsa')


class Coarse(torch.nn.Module):
    """Native Sparse Attention's compressed key: a learned MLP over the patch's 9 token keys (with their positions in
    the patch), starting as the mean-pooled key (zero-initialised residual). Score: the owner's read query . key."""
    def __init__(self, E):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.LayerNorm(9 * E + 9), torch.nn.Linear(9 * E + 9, 256), torch.nn.GELU(), torch.nn.Linear(256, E))
        torch.nn.init.zeros_(self.mlp[-1].weight); torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, q, kt, tv):                                       # q [h, E], kt [h, c, 9, E], tv [c, 9]
        v = tv.float()[None, :, :, None]
        mean = (kt * v).sum(2) / v.sum(2).clamp_min(1)
        x = torch.cat([(kt * v).flatten(2), tv.float()[None].expand(kt.shape[0], -1, -1)], -1)
        return torch.einsum('he,hce->c', q, mean + self.mlp(x)) / q.shape[0]


class Fitter:
    """Progressive validation: each owner's candidates are scored before the update that uses them. Gumbel Reranking's
    relaxed top-k mask (tau 0.5, kappa 1.0, 8 of the candidates) carries the exact, Gumbel or CLaRa credit; NSA's
    coarse-logit gradient is applied to the scores directly."""
    def __init__(self, E):
        torch.manual_seed(112803)
        self.nets = {f: Coarse(E).to(DEV) for f in FITTERS}
        self.opt = {f: torch.optim.Adam(self.nets[f].parameters(), lr=1e-3) for f in FITTERS}
        self.log = []

    def step(self, batch):
        with torch.enable_grad(), torch.autocast(device_type='cuda', enabled=False):
            for f in FITTERS:
                net, opt = self.nets[f], self.opt[f]
                J = 0.
                for q, kt, tv, credit, benefit, hist in batch:
                    sc = net(q, kt, tv)
                    self.log.append((f, len(self.log) // len(FITTERS), hist, spearman(sc.detach().cpu().numpy(), benefit)))
                    if f == 'nsa':
                        J = J + (sc * credit[f]).sum()                  # dL/d(coarse logit), detached
                    else:
                        g = -torch.log(-torch.log(torch.rand(8, len(sc), device=DEV).clamp(1e-9, 1 - 1e-9)))
                        mask = ((g + sc) / 0.5).softmax(-1).amax(0)
                        J = J + (mask * credit[f]).sum()               # first-order predicted change of the loss
                opt.zero_grad(); J.backward(); opt.step()

READ = ('mem_q', 'mem_kv', 'mem_rel', 'mem_out', 'mem_score', 'mem_place', 'mem_psi', 'mem_null',
        'history_time', 'history_screen', 'history_kind')


class Abort(Exception):
    pass


S = {'capture': None, 'abort': False, 'xw': None, 'records': [], 'call': 0}
_sdpa = F.scaled_dot_product_attention


def sdpa(Q, K, V, attn_mask=None, scale=None, **kw):
    """The read's attention (scale 1, a mask with the null column) in explicit fp32, capturing Q, K, V and the output."""
    if S['capture'] is None or 'Q' in S['capture'] or scale != 1. or attn_mask is None:   # only the read's call
        return _sdpa(Q, K, V, attn_mask=attn_mask, scale=scale, **kw)
    with torch.autocast(device_type='cuda', enabled=False):
        lg = (Q.float() @ K.float().transpose(-1, -2)).masked_fill(~attn_mask, -torch.inf)
        o = lg.softmax(-1) @ V.float()
    S['capture'].update(Q=Q, K=K, V=V, mask=attn_mask, o=o)
    if S['abort']:
        raise Abort
    return o.to(V.dtype)


def read_params(den):
    out = []
    for name in READ:
        m = getattr(den, name, None)
        if m is None:
            continue
        if isinstance(m, torch.nn.Parameter):
            out.append(m)
        elif isinstance(m, torch.nn.Module):
            out += list(m.parameters())
    return out


def patch_of():
    pos = torch.arange(C.N, device=DEV)
    return (pos // C.M.GRID) // 3 * 3 + (pos % C.M.GRID) // 3, (pos // C.M.GRID) % 3 * 3 + (pos % C.M.GRID) % 3


def main():
    record, gen, stash = [], {}, {}
    fixed0, inter0, load0, ext0 = A.fixed_fetch, A.interventions, C.load, C.extend_pin

    def extend_pin():
        ext0()
        inner = FR.empty_pin
        def empty_pin(shape, k, nw, bd, dev=DEV):
            p = inner(shape, k, nw, bd, dev)
            for key in ('lane', 'tq', 'gen'):
                p[key] = torch.zeros(shape, dtype=torch.long, device=dev)
            return p
        FR.empty_pin = empty_pin
    C.extend_pin = extend_pin

    def fixed_fetch(mem, side, arm, reserve=4, strategy='entering', budget_probe=False, total=8):
        fetch = fixed0(mem, side, arm, reserve, strategy, budget_probe, total)
        stash['mem'] = mem
        if not hasattr(mem, 'cc_reset'):
            reset = mem.reset
            def counted(lanes):
                for l in list(lanes):
                    gen[int(l)] = gen.get(int(l), 0) + 1
                return reset(lanes)
            mem.reset = mem.cc_reset = counted
        @torch.no_grad()
        def wrapped(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
            p = fetch(score, b, t, xq, belief, k, explore, g, unc_now)
            p['lane'], p['tq'] = b.clone(), t.clone()
            p['gen'] = torch.tensor([gen.get(int(l), 0) for l in b.tolist()], device=DEV)
            return p
        return wrapped

    def interventions(mem, swap, m):
        f = inspect.currentframe().f_back                               # the audit's forward: its clean targets
        S['xw'] = tuple(x[:, -1].float() for x in f.f_locals['xw'])
        S['level'] = int(f.f_locals['s'])
        stash['active'] = True
        return inter0(mem, swap, m)

    def load(arm='c', path=None):
        model, cfg, parts = load0(arm, path)
        den = model.denoiser
        forward = den.forward
        rel = FR.relations(parts)
        cells = rel['cells'].to(DEV)
        pid, pin_pos = patch_of()
        params = read_params(den)

        def one(x, code, pa, memory, fix, episode, valid, pin, mot):
            den.place_input, den.motion_input = pin, mot
            return forward(x, code, pa, memory, fix, episode, valid)

        def pooled(pin1):
            lane, tq = pin1['lane'][:, 0], pin1['tq'][:, 0]
            total = 2 + max(int(tq.max()) - 2, 2)
            with torch.autocast(device_type='cuda', enabled=False):
                p = C.fetcher(stash['mem'], 2, 'entering', total)(den.mem_score, lane, tq, pin1['xq'][:, 0].float(), pin1['belief'][:, 0].float(), total)
            out = {key: v[:, None] for key, v in p.items()}
            out['lane'], out['tq'], out['gen'] = pin1['lane'], pin1['tq'], pin1['gen']
            return out

        def loss_of(out, tgt):
            p, g, v = (o[:, -1].float() for o in out)
            tp, tg, tv = tgt
            return (p - tp).square().sum((-1, -2)) + (g - tg).square().sum((-1, -2)) + (v - tv).square().sum(-1)

        def rule_route(token_mask):
            def route(Q, K, valid, null_key):
                tm = token_mask & valid[:, :, None]
                return tm.any(-1), tm
            route.with_read_logits = True
            return route

        def analyse(args, pin1, mot1, tgt):
            """One request (batch 1). Returns the record for its owners."""
            pool = pooled(pin1)
            k, n = pool['kok'].shape[2], pool['kok'].shape[3]
            if k < 6:
                return None
            valid = pool['kok'][0, 0]                                   # [k, n]
            nq = G.NQ
            base_mask = torch.zeros(1, 1, nq, k, n, dtype=torch.bool, device=DEV)
            base_mask[..., :4, :] = True                               # the rule: 2 recent + 2 entering, whole
            # 1) fp32 forward with gradient at the base: dL/do, dL/dtheta, and the coarse-branch gradient
            req = [p.requires_grad for p in params]
            for p in params:
                p.requires_grad_(True)
            cap = {}
            S['capture'], S['abort'] = cap, False
            den.history_routing = rule_route(base_mask)
            try:
                with torch.enable_grad(), torch.autocast(device_type='cuda', enabled=False):
                    out = one(*args, pool, mot1)
                    L = loss_of(out, tgt).sum()
                    Q, K, V, o = cap['Q'][0], cap['K'][0], cap['V'][0], cap['o'][0]     # [h, nq, E], [h, kn+1, E], [h, kn+1, d]
                    grads = torch.autograd.grad(L, [cap['o'], *params], retain_graph=True, allow_unused=True)
                    delta, gL = grads[0][0].detach(), grads[1:]
                    # Native Sparse Attention's coarse branch over every older patch (mean-pooled keys and values)
                    tok = valid[2:, :C.N]                               # [k-2, N] older map tokens
                    memb = F.one_hot(pid, 9).float()                    # [N, 9]
                    cnt = torch.einsum('fn,np->fp', tok.float(), memb)  # [k-2, 9]
                    okp = cnt > 0
                    Kold = K[:, :k * n].unflatten(1, (k, n))[:, 2:, :C.N]   # [h, k-2, N, E]
                    Vold = V[:, :k * n].unflatten(1, (k, n))[:, 2:, :C.N]
                    wpatch = tok.float()[..., None] * memb[None] / cnt.clamp_min(1)[:, None]    # [k-2, N, 9]
                    Kc = torch.einsum('hfne,fnp->hfpe', Kold.float(), wpatch).flatten(1, 2)    # [h, (k-2)*9, E]
                    Vc = torch.einsum('hfne,fnp->hfpe', Vold.float(), wpatch).flatten(1, 2)
                    lc = (Q.float() @ Kc.transpose(-1, -2)).masked_fill(~okp.flatten()[None, None], -torch.inf)
                    ac = lc.softmax(-1)
                    oc = ac @ Vc                                        # [h, nq, d]
                    J = (delta * oc).sum()
                    gJ = torch.autograd.grad(J, params, allow_unused=True)
            finally:
                S['capture'] = None
                den.history_routing = None
                for p, r in zip(params, req):
                    p.requires_grad_(r)
            with torch.no_grad():
                Q, K, V, o = (t.detach().float() for t in (Q, K, V, o))
                lc, ac, Vc, oc = lc.detach(), ac.detach(), Vc.detach(), oc.detach()
                mask = cap['mask'][0, 0]                                # [nq, kn+1]
                lg = Q @ K.transpose(-1, -2)                            # [h, nq, kn+1]
                lse = lg.masked_fill(~mask[None], -torch.inf).logsumexp(-1)   # [h, nq]
                # owners
                lane, tq, xq = pool['lane'][:, 0], pool['tq'][:, 0], pool['xq'][:, 0].float()
                mem = stash['mem']
                Fm = max(int(tq.max()), 1)
                cov, _ = SD.cover_of(mem, lane, tq, xq, Fm)
                kind, age = SD.kinds_of(cov, tq)
                hist = ((kind == 1) & (age > 4))[0]
                rng = np.random.default_rng(int(tq[0]) * 7919 + int(lane[0]) + 31 * S['level'])
                hw = torch.nonzero(hist)[:, 0].cpu().numpy()
                ow = torch.nonzero(~hist)[:, 0].cpu().numpy()
                owners = [(int(w), 1) for w in rng.permutation(hw)[:OWN_HIST]] + [(int(w), 0) for w in rng.permutation(ow)[:OWN_OTHER]]
                ids = pool['frames'][0, 0]
                src = G_aligned(mem, lane, xq, pool['frames'][:, 0], pool['fok'][:, 0], rel)[0]   # [nW, k]
                cand_ok = okp.clone()                                   # [k-2, 9], older frames' patches
                cand_ok[:2] = False                                     # slots 2-3 are already read whole
                slot_ok = okp[:2]                                       # the owner's selected old patches: slots 2-3
                recs = []
                reps = []                                               # (owner index, slot, patch)
                for oi, (w, ishist) in enumerate(owners):
                    qi = int(cells[w])
                    full = (lg[:, qi, :k * n].unflatten(-1, (k, n))[:, 2:, :C.N]).masked_fill(~tok[None], -torch.inf)
                    fullp = torch.stack([full[..., pid == p].logsumexp(-1) for p in range(9)], -1).mean(0)   # [k-2, 9]
                    fullp = fullp.masked_fill(~cand_ok, -torch.inf)
                    pick = []
                    flat = fullp.flatten()
                    top = torch.argsort(flat, descending=True)[:PER].tolist()
                    pick += [t for t in top if torch.isfinite(flat[t])]
                    own = []
                    for f in range(2, k):
                        s_ = int(src[w, f])
                        if s_ >= 0 and s_ < C.N and bool(cand_ok[f - 2, pid[s_]]):
                            own.append((f - 2) * 9 + int(pid[s_]))
                    pick += [c for c in rng.permutation(own)[:PER].tolist() if c not in pick]
                    rest = [c for c in torch.nonzero(cand_ok.flatten())[:, 0].tolist() if c not in pick]
                    pick += rng.permutation(rest)[:PER].tolist()
                    pick = [int(c) for c in pick][:3 * PER]
                    if len(pick) < 4:
                        continue
                    recs.append({'w': w, 'qi': qi, 'hist': ishist, 'cands': pick, 'own': [c in own for c in pick]})
                    reps += [(len(recs) - 1, c) for c in pick]
                if not recs:
                    return None
                # 2) exact benefit: replicas of the request, each adding one patch to one owner's read (fp32)
                B = len(reps) + 2
                sel = torch.zeros(B, 5, dtype=torch.long, device=DEV)
                sel[:, :4] = torch.arange(4, device=DEV)
                sel[:, 4] = 4
                tmask = torch.zeros(B, 1, nq, 5, n, dtype=torch.bool, device=DEV)
                tmask[..., :4, :] = True
                for r, (ri, c) in enumerate(reps, start=2):
                    f, p = divmod(c, 9)
                    sel[r, 4] = f + 2
                    row = torch.zeros(n, dtype=torch.bool, device=DEV)
                    row[:C.N] = pid == p
                    tmask[r, 0, recs[ri]['qi'], 4] = row
                rp = {}
                for key, v in pool.items():                             # slot-indexed fields: [1, t, k, ...] -> [B, t, 5, ...]
                    rp[key] = v[0][:, sel].transpose(0, 1).contiguous() if key in SLOT_KEYS else v.expand(B, *v.shape[1:]).contiguous()
                rargs = tuple(tuple(t.expand(B, *t.shape[1:]) for t in a) if isinstance(a, tuple) else a.expand(B, *a.shape[1:]) for a in args)
                den.history_routing = rule_route(tmask)
                try:
                    with torch.autocast(device_type='cuda', enabled=False):
                        rl = []
                        for a in range(0, B, 32):
                            sub = lambda t: t[a:a + 32]
                            pp = {key: sub(v) for key, v in rp.items()}
                            aa = tuple(tuple(map(sub, x)) if isinstance(x, tuple) else sub(x) for x in rargs)
                            den.history_routing = rule_route(tmask[a:a + 32])
                            rl.append(loss_of(one(*aa, pp, mot1.expand(len(pp['kok']), *mot1.shape[1:])), tgt))
                        rl = torch.cat(rl)
                finally:
                    den.history_routing = None
                base_l, dup_l = float(rl[0]), float(rl[1])
                benefit = (rl[0] - rl[2:]).cpu().numpy()
                # 3) coarse scores before and after one step (fp32 partial forwards that stop at the read)
                def scores(step=None):
                    backup = [p.data.clone() for p in params]
                    if step is not None:
                        for p, g in zip(params, step):
                            if g is not None:
                                p.data.add_(g)
                    cap2 = {}
                    S['capture'], S['abort'] = cap2, True
                    den.history_routing = rule_route(base_mask)
                    try:
                        with torch.autocast(device_type='cuda', enabled=False):
                            one(*args, pool, mot1)
                    except Abort:
                        pass
                    finally:
                        S['capture'], S['abort'] = None, False
                        den.history_routing = None
                        for p, b_ in zip(params, backup):
                            p.data.copy_(b_)
                    Q2, K2 = cap2['Q'][0].float(), cap2['K'][0].float()
                    Ko = K2[:, :k * n].unflatten(1, (k, n))[:, 2:, :C.N]
                    Kp = torch.einsum('hfne,fnp->hfpe', Ko, wpatch).flatten(1, 2)
                    return (Q2 @ Kp.transpose(-1, -2)).mean(0)           # [nq, (k-2)*9] mean-pooled score, mean over heads
                rms = lambda gs: torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None) / sum(g.numel() for g in gs if g is not None)).clamp_min(1e-30)
                s0 = scores()
                rL, rJ = rms(gL), rms(gJ)
                shifts = {} if (FIT or DUMP) else {'moc_raw': scores([None if g is None else -STEP * g / rL for g in gL]),
                          'moc_sign': scores([None if g is None else -STEP * g.sign() for g in gL]),
                          'nsa_raw': scores([None if g is None else -STEP * g / rJ for g in gJ]),
                          'nsa_sign': scores([None if g is None else -STEP * g.sign() for g in gJ])}
                # 4) the per-candidate signals (vectorised over each owner's candidates)
                tokidx = torch.full((9, 9), -1, dtype=torch.long, device=DEV)   # [patch, position in patch] -> screen cell
                cellsN = torch.arange(C.N, device=DEV)
                tokidx[pid, pin_pos] = cellsN
                Kq = K[:, :k * n].unflatten(1, (k, n))                   # [h, k, n, E]
                Vq = V[:, :k * n].unflatten(1, (k, n))
                out_recs = []
                fit_batch = []
                for ri, rr in enumerate(recs):
                    qi, cands = rr['qi'], torch.tensor(rr['cands'], device=DEV)
                    fr, pa_ = cands // 9 + 2, cands % 9
                    ti = tokidx[pa_]                                     # [c, 9] candidate tokens
                    tv = valid[fr[:, None], ti]                          # [c, 9]
                    d_, o_ = delta[:, qi], o[:, qi]                      # [h, d]
                    aq = (lg[:, qi, :k * n] - lse[:, qi, None]).exp().unflatten(1, (k, n))   # [h, k, n] weight each token gets
                    wt = aq[:, fr[:, None], ti] * tv[None]               # [h, c, 9]
                    vt = Vq[:, fr[:, None], ti]                          # [h, c, 9, d]
                    kt = Kq[:, fr[:, None], ti]                          # [h, c, 9, E]
                    gum = (wt * torch.einsum('hd,hctd->hct', d_, vt - o_[:, None, None])).sum((0, 2))
                    tot = wt.sum(-1)                                     # [h, c]
                    onew = (o_[:, None] + torch.einsum('hct,hctd->hcd', wt, vt)) / (1 + tot)[..., None]
                    rlin = torch.einsum('hd,hcd->c', d_, onew - o_[:, None])
                    # CLaRa: owner-specific gradients of the slot tokens (its selected old patches: slots 2-3), aligned by
                    # position in the patch, summed over slots
                    sv = valid[2:4][:, tokidx]                           # [2, 9 patches, 9 positions]
                    asl = aq[:, 2:4][:, :, tokidx] * sv[None]            # [h, 2, 9, 9]
                    vsl = Vq[:, 2:4][:, :, tokidx]                       # [h, 2, 9, 9, d]
                    coef = asl * torch.einsum('hd,hjprd->hjpr', d_, vsl - o_[:, None, None, None])
                    DK = torch.einsum('hjpr,he->hre', coef, Q[:, qi])    # [h, 9, E] summed over slots
                    DV = torch.einsum('hjpr,hd->hrd', asl, d_)           # [h, 9, d]
                    cl = (torch.einsum('hre,hcre->hcr', DK, kt) + torch.einsum('hrd,hcrd->hcr', DV, vt))
                    cl = (cl * tv[None]).sum((0, 2))
                    ci = (fr - 2) * 9 + pa_
                    nsa = (ac[:, qi][:, ci] * torch.einsum('hd,hcd->hc', d_, Vc[:, ci] - oc[:, qi][:, None])).sum(0)
                    full = (lg[:, qi, :k * n].unflatten(1, (k, n))[:, fr[:, None], ti]).masked_fill(~tv[None], -torch.inf).logsumexp(-1).mean(0)
                    sig = {'gumbel': (-gum).tolist(), 'readlin': (-rlin).tolist(), 'clara': (-cl).tolist(), 'nsa': (-nsa).tolist(),
                           'pooled': s0[qi, ci].tolist(), 'full': full.tolist()}
                    for key, sh in shifts.items():
                        sig[key] = (sh[qi, ci] - s0[qi, ci]).tolist()
                    b = [float(benefit[i]) for i, (rj, _) in enumerate(reps) if rj == ri]
                    out_recs.append({'hist': rr['hist'], 'own': rr['own'], 'benefit': b, **sig})
                    if DUMP:
                        h_ = lambda t: t.detach().to('cpu', torch.float16)
                        qv = Q[:, qi]
                        comp = torch.stack([torch.einsum('he,hcte->hct', qv[:, a_:b_], kt[..., a_:b_]) for a_, b_ in ((0, 16), (16, 80), (80, 99), (99, 100))], -1)
                        comp = ((comp * tv[None, ..., None]).sum(2) / tv.sum(-1).clamp_min(1)[None, :, None]).mean(0)   # [c, 4]
                        fid = ids[fr]
                        lt = mem.light[lane[0], fid].float()
                        ldist = (lt - mem.light[lane[0], ids[0]].float()).norm(dim=-1)
                        pc = pool['content'][0, 0][..., :16].float()     # the stored coarse tokens [k, n, 16]
                        so = src[rr['w']]                                # [k] stored cell showing the owner's place
                        def tokc(f_):
                            s_ = so[f_]
                            return pc[f_, s_.clamp_min(0)] if int(s_) >= 0 else None
                        base_t = [tokc(j) for j in range(4)]
                        red = []
                        for f_ in fr.tolist():
                            ct = tokc(f_)
                            sims = [float(F.cosine_similarity(ct, bt_, 0)) for bt_ in base_t if bt_ is not None] if ct is not None else []
                            red.append(max(sims) if sims else float('nan'))
                        S.setdefault('dump', []).append({
                            'q': h_(qv), 'k': h_(kt), 'v': h_(vt), 'tv': tv.cpu(), 'o': h_(o_), 'benefit': torch.tensor(b),
                            'gumbel': gum.cpu(), 'clara': cl.cpu(), 'nsa': nsa.cpu(), 'readlin': rlin.cpu(), 'comp': comp.cpu(),
                            'age': (tq[0] - fid).cpu(), 'own': torch.tensor(rr['own']), 'ldist': ldist.cpu(), 'red': torch.tensor(red),
                            'base_shows': torch.tensor([bt_ is not None for bt_ in base_t]), 'pooled': s0[qi, ci].cpu(), 'full': full.cpu(),
                            'hist': rr['hist'], 'level': S['level'], 'episode': int(args[5].flatten()[0]), 'lane': int(lane[0]), 'tq': int(tq[0])})
                    if FIT:
                        bt = torch.tensor(b, device=DEV)
                        fit_batch.append((Q[:, qi], kt, tv, {'exact': -bt, 'gumbel': gum, 'clara': cl, 'nsa': nsa}, np.array(b), rr['hist']))
                if FIT:
                    if 'fitter' not in S:
                        S['fitter'] = Fitter(Q.shape[-1])
                    S['fitter'].step(fit_batch)
                return {'base': base_l, 'dup': dup_l, 'owners': out_recs, 'tq': int(tq[0]), 'pool': k}

        def wrapped(x, code, pa, memory, fix, episode, valid):
            if not stash.pop('active', False):
                return forward(x, code, pa, memory, fix, episode, valid)
            pin, mot = den.place_input, den.motion_input
            last = lambda v: v[:, -1:]
            args = (tuple(map(last, x)), tuple(map(last, code)), last(pa), tuple(map(last, memory)), last(fix), last(episode), last(valid))
            pin1 = {key: v[:, -1:] for key, v in pin.items()}
            trace = None
            try:
                out = forward(x, code, pa, memory, fix, episode, valid)
                trace, den.history_trace = den.history_trace, None        # the audit's trace assumes four slots
                lane = pin1['lane'][:, 0]
                ok = [int(gv) == gen.get(int(l), 0) for l, gv in zip(lane.tolist(), pin1['gen'][:, 0].tolist())]
                ep = S['xw']
                for r in [i for i, o_ in enumerate(ok) if o_]:
                    sub = lambda v: v[r:r + 1]
                    a1 = tuple(tuple(map(sub, a)) if isinstance(a, tuple) else sub(a) for a in args)
                    p1 = {key: sub(v) for key, v in pin1.items()}
                    res = analyse(a1, p1, sub(mot[:, -1:]), tuple(sub(t) for t in ep))
                    if res is not None:
                        res['level'] = S['level']
                        res['lane'] = int(lane[r])
                        S['records'].append(res)
                S['call'] += 1
                if S['call'] % 8 == 0:
                    print('calls', S['call'], 'records', len(S['records']), flush=True)
            finally:
                den.place_input, den.motion_input = pin, mot
                den.history_routing = None
                den.history_trace = trace
            return out

        den.forward = wrapped
        return model, cfg, parts

    A.fixed_fetch, A.interventions, C.load = fixed_fetch, interventions, load
    F.scaled_dot_product_attention = sdpa
    checkpoint0 = C.checkpoint
    C.checkpoint = lambda fn, *a, use_reentrant=False: fn(*a)         # the read without recomputation (exact gradients)
    try:
        A.audit('c', G.WEIGHTS, 'coarse_dump' if DUMP else ('coarse_fit' if FIT else 'coarse_credit'), reserve=2, strategy='entering', total=4)
    finally:
        A.fixed_fetch, A.interventions, C.load, C.extend_pin = fixed0, inter0, load0, ext0
        F.scaled_dot_product_attention = _sdpa
        C.checkpoint = checkpoint0
    if DUMP:
        torch.save(S['dump'], C.OUT / 'coarse_dump.pt')
        print('saved dump', len(S['dump']), flush=True)
        return
    if FIT:
        (C.OUT / 'coarse_fit.json').write_text(json.dumps(S['fitter'].log) + '\n')
        print('saved fit log', len(S['fitter'].log), flush=True)
        return
    (C.OUT / 'coarse_credit.json').write_text(json.dumps(S['records']) + '\n')
    print('saved', len(S['records']), flush=True)


def G_aligned(mem, lane, xq, ids, fok, rel):
    """[r, nW, k]: the stored screen cell of each frame that shows drawn world cell w (the learned view relation), -1 none."""
    nW = rel['nW']
    dx = mem.dec(xq)[:, None] - mem.dec(mem.TH[lane[:, None], ids])
    qq = (dx / C.PL.WIDTH).round().long() - rel['lo']
    inside = (qq >= 0).all(-1) & (qq < rel['span']).all(-1)
    safe = torch.minimum(qq.clamp_min(0), rel['span'] - 1)
    row = rel['lut'][safe[..., 0], safe[..., 1]]
    cmap = rel['cmap'][row.clamp_min(0)].masked_fill(~(inside & (row >= 0) & fok)[..., None], -1)
    source = torch.full((*ids.shape, nW + 1), -1, device=DEV, dtype=torch.long)
    si = torch.arange(cmap.shape[-1], device=DEV).expand_as(cmap)
    source.scatter_(-1, torch.where(cmap >= 0, cmap, nW), si)
    return source[..., :nW].transpose(1, 2)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def report():
    R = json.loads((C.OUT / 'coarse_credit.json').read_text())
    rows = []
    for r in R:
        for o in r['owners']:
            rows.append((r['lane'], r['level'], o))
    out = {'requests_x_levels': len(R), 'owners': len(rows),
           'replica_noise_max_abs': max(abs(r['base'] - r['dup']) for r in R),
           'benefit_abs_median': float(np.median([abs(b) for _, _, o in rows for b in o['benefit']])), 'signals': {}}
    lanes = np.array([l for l, _, _ in rows])
    groups = {'all': np.ones(len(rows), bool), 'history': np.array([o['hist'] == 1 for _, _, o in rows]),
              'other': np.array([o['hist'] == 0 for _, _, o in rows])}
    rng = np.random.default_rng(112802)
    for s in SIGNALS:
        rho = np.array([spearman(np.array(o[s]), np.array(o['benefit'])) for _, _, o in rows])
        top = np.array([float(np.argmax(o[s]) == np.argmax(o['benefit'])) for _, _, o in rows])
        chance = np.array([1. / len(o['benefit']) for _, _, o in rows])
        # does the signal push the patches that show the owner's own place above the others?
        ownd = np.array([np.mean(np.array(o[s])[np.array(o['own'])] > np.median(o[s])) if any(o['own']) and not all(o['own']) else np.nan for _, _, o in rows])
        o2 = {}
        for gname, gm in groups.items():
            m = gm & np.isfinite(rho)
            u = np.unique(lanes[m])
            boots = []
            for _ in range(1000):
                pick = rng.choice(u, len(u))
                idx = np.concatenate([np.nonzero(m & (lanes == l))[0] for l in pick])
                boots.append(rho[idx].mean())
            o2[gname] = {'spearman': [round(float(rho[m].mean()), 3), *np.quantile(boots, (.025, .975)).round(3).tolist()],
                         'top1': round(float(top[gm].mean()), 3), 'top1_chance': round(float(chance[gm].mean()), 3),
                         'own_place_above_median': round(float(np.nanmean(ownd[gm])), 3), 'n': int(m.sum())}
        out['signals'][s] = o2
    lv = {}
    for L in sorted({l for _, l, _ in rows}):
        lv[str(L)] = {s: round(float(np.nanmean([spearman(np.array(o[s]), np.array(o['benefit'])) for _, l, o in rows if l == L])), 3) for s in SIGNALS}
    out['by_level'] = lv
    # how much the true benefit concentrates on own-place patches (what a good signal should find)
    out['benefit_own_vs_other'] = [float(np.mean([b for _, _, o in rows for b, w in zip(o['benefit'], o['own']) if w])),
                                   float(np.mean([b for _, _, o in rows for b, w in zip(o['benefit'], o['own']) if not w]))]
    (C.OUT / 'coarse_credit_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'signals'}, indent=1))
    for s, v in out['signals'].items():
        print(s.ljust(9), '  '.join(f"{g}: rho {x['spearman'][0]:+.3f} [{x['spearman'][1]:+.3f},{x['spearman'][2]:+.3f}] top1 {x['top1']:.2f}/{x['top1_chance']:.2f} own>{x['own_place_above_median']:.2f}" for g, x in v.items()))


if __name__ == '__main__':
    report() if sys.argv[1] == 'report' else main()
