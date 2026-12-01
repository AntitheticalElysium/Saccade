"""Per-block routing of C's historical frames, trained through C's read (Claude, 11-27 night; the user: run the
cheap-scoring, cost and training tests).

Mixture of Contexts' router, adapted: no router parameters. Each stored frame gets one compact key per head, the mean
of its tokens' keys (content key from `mem_kv` + the query-relative time key, and the place key, whose mean over the
frame's cells is a fixed vector rotated by the frame's own phase, since `mem_rel` is linear without bias). Every query
scores every stored frame before t - 2 with it (without the frame score and age bias, which stay in the read as its
level against the null), its scores become a softmax over the pool (one vote per query), and each block of cells
(granularity.groups('block')) takes its top 2. Only the union of the picks is gathered; each query reads the 2
guaranteed recent frames + its block's 2 through C's unchanged read (an `allow` mask). The keys and queries learn
through that attention (Mixture of Contexts: "learns indirectly through the attention mechanism on selected chunks").

Training only: each pick is replaced by a random stored frame with probability P_SUB, so unpicked frames still receive
gradient. This keeps 4 frames per query (Mixture of Contexts' drop-in adds frames and its drop-off removes them; it
publishes neither rate, so 0.2 is my choice, unsourced). A drawn frame whose lane reset to a new episode later in the
same chunk has lost its history in the store and reads the standard 2 + 2 pin instead.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.routed check | train <focus> <updates>
"""
import math
import sys

import torch
from torch.nn import functional as F

from . import cache_free as C
from . import granularity as GR
from .cache_free import FR, PL, DEV, N, G

P_SUB = 0.2
NG = 12                                                                  # block groups (9 map blocks, other periphery, glimpse, lighting)


def payload(mem, lane, ids, fok):
    """C.fetcher's stored-frame payload (cache_free.py lines 46-63) for frames ids [R, S] of lanes [R]."""
    lane = lane[:, None]
    pos = torch.arange(N, device=DEV)
    win = mem.win[lane, ids]
    hit = win[..., None, :] == pos[:, None]
    has = hit.any(-1)
    crop = hit.long().argmax(-1)
    g = mem.g[lane, ids].gather(2, crop[..., None].expand(-1, -1, -1, mem.g.shape[-1])) * has[..., None]
    p = mem.tok[lane, ids]
    v = mem.light[lane, ids]
    content = torch.cat([p, g, has[..., None].to(p.dtype), F.one_hot(crop, G).to(p.dtype) * has[..., None],
                         v[:, :, None].expand(-1, -1, N, -1).to(p.dtype)], -1)
    content = torch.cat([content, F.pad(v.to(p.dtype), (FR.CONTENT - v.shape[-1], 0))[:, :, None]], 2)
    world = PL.tables(mem.p)['world'][:N]
    kok = torch.cat([mem.wm[lane, ids] | (~world)[None, None], torch.ones_like(has[..., :1])], -1) & fok[..., None]
    return content, mem.TH[lane, ids].float(), kok


def age_features(age):
    """cache_free.read's relative-time input."""
    lag = torch.log1p(age)
    return torch.stack([lag / 8, age.clamp_max(4) / 4, *(torch.sin(lag * f) for f in (1., 2., 4.)), torch.cos(lag), torch.cos(lag * 2)], -1)


class Router:
    def __init__(self, den, parts, stash, p_sub=0.):
        self.den, self.stash, self.p_sub = den, stash, p_sub
        self.member = GR.groups('block', parts)                          # [NG, 91]
        self.region = torch.cat([self.member.float().argmax(0)[:N], torch.tensor([10], device=DEV)])   # stored tokens' regions
        self.world_fam = den.history_family == 0                         # [N + 1]

    @torch.no_grad()
    def scores(self, x, pin, idx):
        """[R, nq, F] the queries' region-pooled affinity to every stored frame (granularity's block_region: 11 pooled
        keys per frame, logsumexp over regions of the region's mean logit + log its size), and the candidate mask [R, F]."""
        den, mem = self.den, self.stash['mem']
        nh, hd = C.W.RD['heads'], C.W.RD['head_dim']
        b, t, nq = idx.shape
        lane, tq = pin['lane'].reshape(-1), pin['tq'].reshape(-1)
        Fm = max(int(tq.max()) - 2, 1)
        fr = torch.arange(Fm, device=DEV)
        cand = (fr[None] < (tq[:, None] - 2)) & mem.wm[lane, :Fm].any(-1)    # every stored frame before t - 2
        oh = F.one_hot(self.region, 11).float()                          # [N + 1, 11]
        cnt = oh.sum(0)                                                  # tokens per region (all stored tokens are valid)
        lanes, inv = lane.unique(return_inverse=True)
        cache = self.stash.setdefault('kcache', {})                      # per lane, within one update (cleared at each fetch)
        kreg = []
        for l in lanes.tolist():                                         # each lane's stored frames' region-mean content keys
            have = cache.get(l, torch.zeros(0, 11, nh, hd, device=DEV))
            ks = [have]
            for a in range(len(have), Fm, 256):
                ids = fr[a:a + 256][None]
                content, _, _ = payload(mem, torch.tensor([l], device=DEV), ids, torch.ones_like(ids, dtype=torch.bool))
                kk = den.mem_kv(content.to(x.dtype)).unflatten(-1, (2, nh, hd))[..., 0, :, :].float()   # [1, s, N+1, nh, hd]
                ks.append(torch.einsum('bsnhd,nr->bsrhd', kk, oh)[0] / cnt[:, None, None])
            cache[l] = torch.cat(ks, 0)
            kreg.append(cache[l][:Fm])
        age = (tq[:, None] - fr[None]).clamp_min(0).float()
        tk = den.history_time(age_features(age)).unflatten(-1, (nh, 2 * hd + 1))[..., :hd].float()   # [R, Fm, nh, hd]
        q = den.mem_q(x).unflatten(-1, (nh, hd)).reshape(b * t, nq, nh, hd).float()
        with torch.autocast(device_type='cuda', enabled=False):
            psi = F.pad(den.mem_psi[:N], (0, 0, 0, 1)).float()
            A, B = den.mem_place.float().unbind(1)
            qi = idx.reshape(b * t, nq)
            pq = den.mem_rel(pin['xq'].reshape(b * t, -1).float()[:, None] + psi[qi])
            cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
            qt = den.history_family[qi]
            Qp = torch.cat([A * cq + B * sq, A * sq - B * cq], -1) * (qt == 0)[..., None, None]   # [R, nq, nh, 2PH]
            c = den.mem_rel(psi)                                         # [N + 1, PH] the tokens' offsets
            wf = (den.history_family == 0).float()[:, None, None] * oh[:, :, None] / cnt[None, :, None]   # [N+1, 11, 1]
            Cb, Sb = (c.cos()[:, None] * wf).sum(0), (c.sin()[:, None] * wf).sum(0)   # [11, PH] region means (non-world: 0)
            screen = den.history_screen.weight.float()
            qs = screen[qi] * (qt == 1)[..., None]                       # [R, nq, w]
            ksr = torch.einsum('nw,nr->rw', screen * (den.history_family == 1).float()[:, None], oh) / cnt[:, None]
            kind = torch.einsum('nk,nr->rk', F.one_hot(den.history_family, 3).float(), oh) / cnt[:, None]
            extra = qs @ ksr.T + den.history_kind.float()[qt] @ kind.T + cnt.log()   # [R, nq, 11] the same for every head
            R = torch.zeros(b * t, nq, Fm, device=DEV)
            for li, l in enumerate(lanes.tolist()):                      # per lane, in chunks of stored frames (memory)
                rows = torch.nonzero(inv == li)[:, 0]
                ql, Qpl, el = q[rows], Qp[rows], extra[rows]
                for f0 in range(0, Fm, 256):
                    f1 = min(f0 + 256, Fm)
                    a_ = den.mem_rel(mem.TH[l, f0:f1].float())           # [s, PH] the frames' phases
                    Kp = torch.cat([a_.cos()[:, None] * Cb - a_.sin()[:, None] * Sb,
                                    a_.sin()[:, None] * Cb + a_.cos()[:, None] * Sb], -1)   # [s, 11, 2PH]
                    acc = 0
                    for h in range(nh):
                        lg = torch.einsum('rqd,sgd->rqsg', ql[:, :, h], kreg[li][f0:f1, :, h]) / math.sqrt(hd) \
                            + (torch.einsum('rqd,rsd->rqs', ql[:, :, h], tk[rows, f0:f1, h]) / math.sqrt(hd))[..., None] \
                            + torch.einsum('rqp,sgp->rqsg', Qpl[:, :, h], Kp) + el[:, :, None]
                        acc = acc + lg.logsumexp(-1) / nh
                    R[rows, :, f0:f1] = acc
        return R, cand

    @torch.no_grad()
    def picks(self, x, pin, idx):
        """[R, NG, 2] each group's two frames (-1: none) and the member matrix used [NG, nq]."""
        R, cand = self.scores(x, pin, idx)
        nq = idx.shape[-1]
        member = self.member if nq == GR.NQ else torch.ones(1, nq, dtype=torch.bool, device=DEV)   # glimpse-only pass
        p = R.masked_fill(~cand[:, None], -torch.inf).softmax(-1).nan_to_num(0.)
        S = torch.einsum('gq,rqf->rgf', member.float(), p).masked_fill(~cand[:, None], -1.)
        val, top = S.topk(min(2, S.shape[-1]), -1)
        top = torch.where(val > -1, top, -1)
        if top.shape[-1] < 2:
            top = F.pad(top, (0, 2 - top.shape[-1]), value=-1)
        if self.p_sub > 0:                                               # training: replace a pick by a random stored frame
            rnd = pin['rnd'].reshape(-1, NG, 2, 2)[:, :len(member)]
            count = cand.sum(-1)                                         # [R]
            k = (rnd[..., 1] * count[:, None, None]).long().clamp(max=(count - 1).clamp(min=0)[:, None, None])
            cum = cand.long().cumsum(-1)                                 # the k-th candidate's frame index
            rand = torch.searchsorted(cum, (k + 1).flatten(1)).view_as(k)
            sub = (rnd[..., 0] < self.p_sub) & (count > 0)[:, None, None]
            top = torch.where(sub, rand, top)
        return top, member

    @torch.no_grad()
    def expand(self, x, pin, idx):
        """The read's pin for this tile: 2 recent + the union of the groups' picks, with each query's allow mask."""
        mem, den = self.stash['mem'], self.den
        b, t, nq = idx.shape
        Rn = b * t
        flat = {k: v.reshape(Rn, *v.shape[2:]) for k, v in pin.items()}
        lane, tq = flat['lane'], flat['tq']
        gen = self.stash['gen']
        ok = torch.tensor([int(g_) == gen.get(int(l), 0) for l, g_ in zip(lane.tolist(), flat['gen'].tolist())], device=DEV)
        ok &= flat['fok'].any(-1)
        top, member = self.picks(x, pin, idx)                            # [Rn, ng, 2]
        ng = len(member)
        rec = torch.where(flat['fok'][:, :2], flat['frames'][:, :2], -1)  # the 2 guaranteed recent frames
        slots = torch.cat([rec, top.flatten(1)], 1)                      # [Rn, 2 + 2 ng]
        std = torch.where(flat['fok'], flat['frames'], -1)               # fallback: the standard 2 + 2
        slots = torch.where(ok[:, None], slots, F.pad(std, (0, slots.shape[1] - std.shape[1]), value=-1))
        big = torch.iinfo(torch.long).max
        key = torch.where(slots >= 0, slots, big)
        sk, order = key.sort(-1)
        first = torch.ones_like(sk, dtype=torch.bool); first[:, 1:] = sk[:, 1:] != sk[:, :-1]
        first &= sk != big
        pos_sorted = first.long().cumsum(-1) - 1                          # union position of each sorted slot
        U = max(int(first.sum(-1).max()), 1)
        uid = torch.full((Rn, U), 0, dtype=torch.long, device=DEV)
        uok = torch.zeros(Rn, U, dtype=torch.bool, device=DEV)
        rr = torch.arange(Rn, device=DEV)[:, None].expand_as(sk)
        uid[rr[first], pos_sorted[first]] = sk[first]
        uok[rr[first], pos_sorted[first]] = True
        where = torch.empty_like(pos_sorted); where.scatter_(1, order, pos_sorted)   # slot -> union position
        where = torch.where(slots >= 0, where, -1)
        hot = F.one_hot(where.clamp(min=0), U).bool() & (where >= 0)[..., None]       # [Rn, S, U]
        recent_u = hot[:, :2].any(1)                                     # [Rn, U]
        group_u = hot[:, 2:].reshape(Rn, ng, 2, U).any(2)                # [Rn, ng, U]
        allow = recent_u[:, None] | torch.einsum('gq,rgu->rqu', member.float(), group_u.float()).bool()
        allow = torch.where(ok[:, None, None], allow, uok[:, None].expand(-1, nq, -1))   # fallback rows: all 4 for all
        content, fth, kok = payload(mem, lane, uid, uok)
        with torch.autocast(device_type='cuda', enabled=False):
            facts, _ = mem.facts(lane, tq, flat['xq'].float(), max(int(tq.max()), 1))
        facts = facts.gather(1, uid.clamp(max=facts.shape[1] - 1)[..., None].expand(-1, -1, FR.NF)) * uok[..., None]
        out = dict(pin)
        new = {'content': content, 'fth': fth, 'facts': facts.float(), 'kok': kok, 'frames': uid, 'fok': uok,
               'age': (tq[:, None] - uid).clamp_min(0) * uok, 'allow': allow & uok[:, None]}
        out.update({k: v.reshape(b, t, *v.shape[1:]) for k, v in new.items()})
        self.stash['last'] = {'ok': ok, 'U': U, 'top': top}
        return out


def patch(router_on, p_sub, stash):
    """Monkeypatch cache_free for one run: the fetch carries lane / time / store generation / random draws, and loading
    installs the router. Returns an undo function."""
    gen = stash.setdefault('gen', {})
    fetcher0, load0, extend0 = C.fetcher, C.load, C.extend_pin

    def extend_pin():
        extend0()
        inner = FR.empty_pin
        def empty_pin(shape, k, nw, bd, dev=DEV):
            p = inner(shape, k, nw, bd, dev)
            for key in ('lane', 'tq', 'gen'):
                p[key] = torch.zeros(shape, dtype=torch.long, device=dev)
            p['rnd'] = torch.zeros(*shape, NG, 2, 2, device=dev)
            return p
        FR.empty_pin = empty_pin

    def fetcher(mem, reserve=C.RECENT, strategy='entering', total=C.RECENT + C.OLD):
        fetch = fetcher0(mem, reserve, strategy, total)
        stash['mem'] = mem
        if not hasattr(mem, 'routed_reset'):
            reset = mem.reset
            def counted(lanes):
                for l in list(lanes):
                    gen[int(l)] = gen.get(int(l), 0) + 1
                return reset(lanes)
            mem.reset = mem.routed_reset = counted

        @torch.no_grad()
        def wrapped(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
            stash['kcache'] = {}                                         # a new chunk: the pooled keys are recomputed
            p = fetch(score, b, t, xq, belief, k, explore, g, unc_now)
            p['lane'], p['tq'] = b.clone(), t.clone()
            p['gen'] = torch.tensor([gen.get(int(l), 0) for l in b.tolist()], device=DEV)
            p['rnd'] = torch.rand(len(b), NG, 2, 2, device=DEV, generator=g) if g is not None else torch.zeros(len(b), NG, 2, 2, device=DEV)
            return p
        return wrapped

    def load(arm='c', path=None):
        model, cfg, parts = load0(arm, path)
        if router_on:
            den = model.denoiser
            r = Router(den, parts, stash, p_sub)
            den.history_expand = r.expand
            stash['router'] = r
            forward = den.forward
            def no_trace(*a, **kw):                                      # the audit's trace assumes four slots
                den.history_trace = None
                return forward(*a, **kw)
            den.forward = no_trace
        return model, cfg, parts

    C.fetcher, C.load, C.extend_pin = fetcher, load, extend_pin

    def undo():
        C.fetcher, C.load, C.extend_pin = fetcher0, load0, extend0
    return undo


def check():
    """The training path's region-pooled scores and picks against an independent token-level computation of
    granularity's block_region score, on the frozen control's DEV audit, target frames only."""
    stash = {}
    undo = patch(True, 0., stash)
    tally = [0, 0, 0.]
    load_routed = C.load

    def load(arm='c', path=None):
        model, cfg, parts = load_routed(arm, path)
        den = model.denoiser
        expand0 = den.history_expand
        def expand(x, pin, idx):
            out = expand0(x, pin, idx)
            if idx.shape[-1] == GR.NQ and tally[1] < 3000:
                compare(stash['router'], x[:, -1:], {k: v[:, -1:] for k, v in pin.items()}, idx[:, -1:])
            return out
        den.history_expand = expand
        return model, cfg, parts

    @torch.no_grad()
    def compare(r, x, pin, idx):
        den, mem = r.den, stash['mem']
        nh, hd = C.W.RD['heads'], C.W.RD['head_dim']
        b, t, nq = idx.shape
        R_, cand = r.scores(x, pin, idx)
        lane, tq = pin['lane'].reshape(-1), pin['tq'].reshape(-1)
        Fm = R_.shape[-1]
        ids = torch.arange(Fm, device=DEV)[None].expand(b * t, -1)
        content, fth, kok = payload(mem, lane, ids, cand)
        kk = den.mem_kv(content.to(x.dtype)).unflatten(-1, (2, nh, hd))[..., 0, :, :].float()
        tk = den.history_time(age_features((tq[:, None] - ids).clamp_min(0).float())).unflatten(-1, (nh, 2 * hd + 1))[..., :hd].float()
        q = den.mem_q(x).unflatten(-1, (nh, hd)).reshape(b * t, nq, nh, hd).float()
        with torch.autocast(device_type='cuda', enabled=False):
            psi = F.pad(den.mem_psi[:N], (0, 0, 0, 1)).float()
            A, B = den.mem_place.float().unbind(1)
            pq = den.mem_rel(pin['xq'].reshape(b * t, -1).float()[:, None] + psi[idx.reshape(b * t, nq)])
            cq, sq = pq.cos()[..., None, :], pq.sin()[..., None, :]
            fam = den.history_family[idx.reshape(b * t, nq)]
            Qp = torch.cat([A * cq + B * sq, A * sq - B * cq], -1) * (fam == 0)[..., None, None]
            pk = den.mem_rel(fth[:, :, None] + psi)
            Kp = torch.cat([pk.cos(), pk.sin()], -1) * (den.history_family == 0)[..., None]
            screen = den.history_screen.weight.float()
            qs = screen[idx.reshape(b * t, nq)] * (fam == 1)[..., None]
            ks = screen * (den.history_family == 1).float()[:, None]
            kind = F.one_hot(den.history_family, 3).float()
            oh = F.one_hot(r.region, 11).float()
            cnt = oh.sum(0)
            Rref = 0
            for h in range(nh):                                          # token logits, then region means (block_region)
                lg = torch.einsum('rqd,rfnd->rqfn', q[:, :, h], kk[..., h, :] + tk[:, :, None, h]) / math.sqrt(hd) \
                    + torch.einsum('rqp,rfnp->rqfn', Qp[:, :, h], Kp) \
                    + (qs @ ks.T + den.history_kind.float()[fam] @ kind.T)[:, :, None]
                reg = torch.einsum('rqfn,ng->rqfg', lg, oh) / cnt + cnt.log()
                Rref = Rref + reg.logsumexp(-1) / nh
        def top(Rx):
            p = Rx.masked_fill(~cand[:, None], -torch.inf).softmax(-1).nan_to_num(0.)
            S = torch.einsum('gq,rqf->rgf', r.member.float(), p).masked_fill(~cand[:, None], -1.)
            return S.topk(2, -1).indices.sort(-1).values
        keep = cand.sum(-1) >= 2
        same = (top(R_) == top(Rref)).all(-1)[keep]
        tally[0] += int(same.sum()); tally[1] += same.numel()
        tally[2] = max(tally[2], float((R_ - Rref).masked_fill(~cand[:, None], 0).abs().max()))

    C.load = load
    try:
        GR.A.audit('c', GR.WEIGHTS, 'routed_check', chunks=3, reserve=2, strategy='entering', total=4)
    finally:
        C.load = load_routed
        undo()
    print(f'groups whose two picks agree: {tally[0]} / {tally[1]}; max score difference {tally[2]:.3e}', flush=True)


def evaluate(label, weights, router_on):
    """Codex's DEV audit (2 guaranteed + 2) with or without the router; unpoolable requests read the standard pin."""
    stash = {}
    undo = patch(router_on, 0., stash)
    try:
        GR.A.audit('c', weights, label, reserve=2, strategy='entering', total=4)
    finally:
        undo()


def train(focus, updates, cap):
    stash = {}
    undo = patch(focus == 'block_routed', P_SUB, stash)
    try:
        C.train(updates, cap, focus, GR.WEIGHTS, reserve=2, total=4)
    finally:
        undo()


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'eval':                                          # eval <label> <weights> <routed 0|1>
        evaluate(sys.argv[2], C.OUT / sys.argv[3], sys.argv[4] == '1')
    else:                                                                # train <focus> <updates> [cap]
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2400)
