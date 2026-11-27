"""Every cell fetching cells across memory, or blocks? (the user, 11-28: does the brain analogy fit per-cell retrieval of
stored cells, or blocks, perhaps overlapping?) Frozen C-800 control, granularity.py's harness: the same 781 poolable DEV
requests, noise and levels, the two guaranteed recent frames read whole, the null always readable, and C's read unchanged
(frame score and age bias in every logit). Only what each query may read from the older store changes.

Key granularity (what a retrieved unit is), the query side per cell:
    knn{K}    single tokens: the K older stored tokens the query's own dense read attends most, its attention
              probabilities summed over heads (Native Sparse Attention's aggregation across the heads that share a
              selection; Memorizing Transformers' per-query top-k over a token memory). K = 8, 32, 164 (164 = the rule's
              two older frames of 82 tokens)
    patch{M}  chunks: the M older 3x3 patches (each stored frame's nine non-overlapping 3x3 blocks of its 9x9 view, and
              its lighting token as a chunk of one) with the most summed attention. M = 18 (at most 162 tokens)
    granularity.py's cell arm: whole frames, two per query, by the query's own vote
Query granularity (who chooses), frame keys:
    window    overlapping windows: each map cell's two older frames are chosen by the summed votes of its 3x3
              neighbourhood of map cells (granularity.py's vote), so neighbouring cells' choices overlap and every cell
              keeps its own two frames; the other queries vote as in block
    granularity.py's cell (each query alone) and block (nine non-overlapping map blocks)
Check:
    windowid  window's code with each query voting alone: must reproduce granularity.py's cell arm exactly

Diagnostics per level (map-cell queries; history cells = memory cells whose newest earlier sighting is older than 4
frames, granularity.py's 'archived'): older tokens read per query, the share of them that show the query's own place
(the learned view relation), distinct older frames per query, and the overlap (Jaccard) of the older frames read by
4-neighbouring map cells.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.token_read knn 32 | patch 18 | window | windowid | report
"""
import json
import sys

import numpy as np
import torch

from . import cache_free as C
from . import granularity as G
from .cache_free import DEV, FR

LV = len(G.A.PA.LEVELS)
SD = G.SD
state = {'call': 0, 'pool': None, 'stats': None}


WORLDQ = None


def tag(arm, k):
    return f'_tok_{arm}{k if not arm.startswith("window") else ""}'


def voters(parts, alone=False):
    """[NQ owner, NQ voter]: each map cell's 3x3 neighbourhood of map cells; other queries as in block. alone: every query
    votes alone (granularity.py's cell arm)."""
    if alone:
        return torch.eye(G.NQ, dtype=torch.bool, device=DEV)
    blk = G.groups('block', parts).float()
    V = blk.T @ blk > 0
    world = C.PL.tables(parts)['world'][:C.N].to(DEV)
    pos = torch.arange(C.N, device=DEV)
    r, c = pos // C.M.GRID, pos % C.M.GRID
    near = ((r[:, None] - r[None]).abs() <= 1) & ((c[:, None] - c[None]).abs() <= 1) & world[None]
    V[:C.N, :C.N] = torch.where(world[:, None], near, V[:C.N, :C.N])
    return V


def patch_ids():
    pos = torch.arange(C.N, device=DEV)
    pid = (pos // C.M.GRID) // 3 * 3 + (pos % C.M.GRID) // 3
    return torch.cat([pid, pid.new_tensor([9])])                       # [82]: nine 3x3 blocks + the lighting token


def head_summed_probs(q, keys, v, null_key):
    """The dense read's attention probabilities over every pool token, summed over heads: q [nq, nh, E] (the read's
    full query), keys [k, n, nh, E] (with the bias column), v [k, n] -> [nq, k, n]."""
    hd = null_key.shape[-1]
    P = 0
    for h in range(q.shape[1]):
        lg = torch.einsum('qe,kne->qkn', q[:, h], keys[:, :, h]).masked_fill(~v[None], -torch.inf)
        nl = q[:, h, :hd] @ null_key[h].float()
        z = torch.cat([lg.flatten(1), nl[:, None]], -1).softmax(-1)
        P = P + z[:, :-1].unflatten(-1, lg.shape[1:])
    return P


def aligned_source(mem, lane, xq, ids, fok, rel):
    """[r, nW, k]: the stored screen cell of frame ids[r, k] that shows drawn world cell w (the learned view relation), -1 none."""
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


def record_stats(token, stash):
    """Per level: what the map-cell queries read from the older store."""
    lane, tq, xq, ids, fok = state['pool']
    mem = stash['mem']
    rel = FR.relations(mem.p)
    cells = rel['cells']
    old = token[:, cells, 2:]                                         # [r, nW, k-2, n]
    src = aligned_source(mem, lane, xq, ids, fok, rel)[:, :, 2:]      # [r, nW, k-2]
    hit = old.gather(-1, src.clamp_min(0)[..., None]).squeeze(-1) & (src >= 0)
    n_old = old.sum((2, 3)).float()
    n_hit = hit.sum(-1).float()
    frames = old.any(-1)                                              # [r, nW, k-2]
    Fm = max(int(tq.max()), 1)
    cov, _ = SD.cover_of(mem, lane, tq, xq, Fm)
    kind, age = SD.kinds_of(cov, tq)
    hist = (kind == 1) & (age > 4)
    pos = cells
    r_, c_ = pos // C.M.GRID, pos % C.M.GRID
    adj = ((r_[:, None] - r_[None]).abs() + (c_[:, None] - c_[None]).abs()) == 1
    a, b = torch.nonzero(torch.triu(adj), as_tuple=True)
    inter = (frames[:, a] & frames[:, b]).sum(-1).float()
    union = (frames[:, a] | frames[:, b]).sum(-1).float()
    jac = inter / union.clamp_min(1)
    pair_ok = union > 0
    lv = (state['call'] - 1) % LV
    s = state['stats'].setdefault(str(G.A.PA.LEVELS[lv]), {})
    for name, m in (('all', torch.ones_like(hist)), ('history', hist)):
        d = s.setdefault(name, {'queries': 0, 'old_tokens': 0., 'own_place_tokens': 0., 'frames': 0., 'own_place_any': 0})
        d['queries'] += int(m.sum())
        d['old_tokens'] += float((n_old * m).sum())
        d['own_place_tokens'] += float((n_hit * m).sum())
        d['frames'] += float((frames.sum(-1) * m).sum())
        d['own_place_any'] += int(((n_hit > 0) & m).sum())
    d = s.setdefault('neighbours', {'pairs': 0, 'jaccard': 0.})
    d['pairs'] += int(pair_ok.sum())
    d['jaccard'] += float((jac * pair_ok).sum())


def make_router(arm, K, V, stash, VW=None):
    pid = patch_ids()

    @torch.no_grad()
    def route(Q, Kt, valid, null_key):
        b, t, k, n = valid.shape
        nq = Q.shape[-3]
        with torch.autocast(device_type='cuda', enabled=False):
            q, keys, v = Q.flatten(0, 1).float(), Kt.flatten(0, 1).float(), valid.flatten(0, 1)
            token = torch.zeros(len(q), nq, k, n, dtype=torch.bool, device=DEV)
            token[:, :, :2] = v[:, None, :2]                         # the two guaranteed recent frames, whole
            cand = v.clone()
            cand[:, :2] = False                                       # every valid older stored token
            frame_vote = arm in ('window', 'windowid') or arm.endswith('map')
            token_pick = not arm.startswith('window')
            if frame_vote:                                            # granularity.py's vote, without the bias column
                R = 0
                for h in range(q.shape[2]):
                    lg = torch.einsum('rqe,rkne->rqkn', q[:, :, h, :-1], keys[:, :, :, h, :-1])
                    R = R + lg.masked_fill(~v[:, None], -1e4).logsumexp(-1) / q.shape[2]
                fc = cand.any(-1)
                p = R.masked_fill(~fc[:, None], -torch.inf).softmax(-1).nan_to_num(0.)
                S = torch.einsum('oq,rqk->rok', V.float(), p).masked_fill(~fc[:, None], -1.)
                top = S.topk(2, -1).indices
                chosen = torch.zeros_like(S, dtype=torch.bool).scatter_(-1, top, True) & fc[:, None]
                vote = chosen[..., None] & v[:, None]
                token |= vote if not token_pick else vote & ~WORLDQ[None, :, None, None]
            if token_pick:
                for i in range(len(q)):
                    P = head_summed_probs(q[i], keys[i], v[i], null_key)
                    if arm.startswith('winpatch'):                    # each map cell's 3x3 neighbourhood votes
                        P = torch.einsum('oq,qkn->okn', VW.float(), P * cand[i][None])
                    P = P.masked_fill(~cand[i][None], -1.)
                    rows_ = WORLDQ if arm.endswith('map') else torch.ones_like(WORLDQ)
                    P = P.masked_fill(~rows_[:, None, None], -1.)        # map arms: only map-cell queries pick tokens
                    if arm.startswith('knn'):
                        idx = P.flatten(1).topk(min(K, P[0].numel()), -1).indices
                        sel = torch.zeros(nq, k * n, dtype=torch.bool, device=DEV).scatter_(-1, idx, True)
                        token[i] |= sel.view(nq, k, n) & cand[i][None] & rows_[:, None, None]
                    else:                                             # patch: summed attention mass per chunk
                        mass = torch.zeros(nq, k, 10, device=DEV).index_add_(2, pid, P.clamp_min(0))
                        has = torch.zeros(k, 10, device=DEV).index_add_(1, pid, cand[i].float()) > 0
                        mass = mass.masked_fill(~has[None], -1.)
                        idx = mass.flatten(1).topk(min(K, mass[0].numel()), -1).indices
                        sel = torch.zeros(nq, k * 10, dtype=torch.bool, device=DEV).scatter_(-1, idx, True)
                        token[i] |= sel.view(nq, k, 10)[..., pid] & cand[i][None] & rows_[:, None, None]
            allow = token.any(-1)
            stash['chosen'] = (allow & cand.any(-1)[:, None]).reshape(b, t, nq, k)
            stash['allow'] = allow.reshape(b, t, nq, k)
            stash['token_keep'] = token
            record_stats(token, stash)
        return stash['allow'], token.reshape(b, t, nq, k, n)
    route.with_read_logits = True
    return route


def run(arm, K):
    G.TAG = tag(arm, K)
    state['stats'], state['call'] = {}, 0
    router0, fetcher0, inter0 = G.router, C.fetcher, G.A.interventions

    def fetcher(mem, reserve=C.RECENT, strategy='entering', total=C.RECENT + C.OLD):
        fetch = fetcher0(mem, reserve, strategy, total)
        def wrapped(score, b, t, xq, belief, k, *a, **kw):
            out = fetch(score, b, t, xq, belief, k, *a, **kw)
            state['pool'] = (b, t, xq.float(), out['frames'], out['fok'])
            return out
        return wrapped

    def counted(mem, swap, m):
        state['call'] += 1
        return inter0(mem, swap, m)
    V = None

    def router(mode, member, stash):
        nonlocal V
        global WORLDQ
        if V is None:
            V = voters(stash['mem'].p, alone=(arm in ('windowid',) or arm.endswith('map')))
            WORLDQ = torch.zeros(G.NQ, dtype=torch.bool, device=DEV)
            WORLDQ[:C.N] = C.PL.tables(stash['mem'].p)['world'][:C.N].to(DEV)
        return make_router(arm, K, V, stash, voters(stash['mem'].p))
    G.router, C.fetcher, G.A.interventions = router, fetcher, counted
    try:
        G.main('cell')
    finally:
        G.router, C.fetcher, G.A.interventions = router0, fetcher0, inter0
    out = {}
    for lv, s in state['stats'].items():
        o = {}
        for name in ('all', 'history'):
            d = s[name]
            o[name] = {'queries': d['queries'], 'old_tokens_per_query': d['old_tokens'] / max(d['queries'], 1),
                       'own_place_share_of_old_tokens': d['own_place_tokens'] / max(d['old_tokens'], 1),
                       'queries_reading_own_place': d['own_place_any'] / max(d['queries'], 1),
                       'older_frames_per_query': d['frames'] / max(d['queries'], 1)}
        o['neighbour_jaccard'] = s['neighbours']['jaccard'] / max(s['neighbours']['pairs'], 1)
        out[lv] = o
    (C.OUT / f'gran_cell{G.TAG}_stats.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1), flush=True)


FILES = {'rule': 'gran_entering', 'cell': 'gran_cell', 'block': 'gran_block', 'window': 'gran_cell_tok_window',
         'windowid': 'gran_cell_tok_windowid', 'knn8': 'gran_cell_tok_knn8', 'knn32': 'gran_cell_tok_knn32',
         'knn164': 'gran_cell_tok_knn164', 'patch18': 'gran_cell_tok_patch18', 'dense': 'gran_dense',
         'knnmap32': 'gran_cell_tok_knnmap32', 'knnmap164': 'gran_cell_tok_knnmap164', 'patchmap18': 'gran_cell_tok_patchmap18',
         'winpatchmap18': 'gran_cell_tok_winpatchmap18'}
PAIRS = [(a, 'rule') for a in ('cell', 'block', 'window', 'knn8', 'knn32', 'knn164', 'patch18', 'dense')] + \
        [('knn164', 'cell'), ('patch18', 'cell'), ('knn164', 'patch18'), ('knn32', 'knn164'), ('window', 'cell'),
         ('window', 'block'), ('windowid', 'cell'), ('knnmap32', 'cell'), ('knnmap164', 'cell'), ('patchmap18', 'cell'),
         ('knnmap164', 'patchmap18'), ('knnmap32', 'rule'), ('patchmap18', 'rule'),
         ('winpatchmap18', 'patchmap18'), ('winpatchmap18', 'cell'), ('winpatchmap18', 'rule'), ('winpatchmap18', 'knnmap32')]
KEYS = ('full', 's0_full', 'previous_still', 'previous_moved', 'archived_return', 'recent_return', 'new', 'hud', 'glimpse', 'lighting')


def report():
    rows = {a: (np.load(C.OUT / f'{f}.npz'), np.load(C.OUT / f'{f}_diag.npz')) for a, f in FILES.items()
            if (C.OUT / f'{f}_diag.npz').exists()}
    ref, rd = rows['rule']
    ok = rd['poolable'].astype(bool)
    eps, ix = np.unique(ref['ep'][ok], return_inverse=True)
    draw = np.random.default_rng(112801).integers(len(eps), size=(2000, len(eps)))
    for a, (r, d) in rows.items():
        assert np.array_equal(r['ep'], ref['ep']) and np.array_equal(r['time'], ref['time']), a
        assert np.array_equal(d['poolable'].astype(bool), ok), a

    def ratio(x, y):
        dd, bb = np.bincount(ix, weights=(x - y)[ok]), np.bincount(ix, weights=y[ok])
        v = 100 * dd[draw].sum(1) / bb[draw].sum(1).clip(1e-12)
        return [round(100 * dd.sum() / bb.sum(), 3), *np.quantile(v, (.025, .975)).round(3).tolist()]
    out = {'requests': int(ok.sum()), 'episodes': len(eps), 'comparisons': {}, 'reach': {}, 'stats': {}}
    for x, y in PAIRS:
        if x in rows and y in rows:
            out['comparisons'][f'{x} vs {y}'] = {k: ratio(rows[x][0]['intact/' + k], rows[y][0]['intact/' + k]) for k in KEYS}
            out['comparisons'][f'{x} vs {y}']['max_abs_diff_full'] = float(np.abs(rows[x][0]['intact/full'] - rows[y][0]['intact/full'])[ok].max())
    for a, (r, d) in rows.items():
        o = {}
        for lv in G.A.PA.LEVELS:
            g = lambda key: np.nan_to_num(d[f'L{lv}_{key}'][ok]) if f'L{lv}_{key}' in d else None
            arch = g('archived').sum()
            o[str(lv)] = {'history_frame_reach': float(g('archived_covered').sum() / arch)}
            if g('archived_token_covered') is not None:
                o[str(lv)]['history_token_reach'] = float(g('archived_token_covered').sum() / arch)
        out['reach'][a] = o
        sf = C.OUT / f'{FILES[a]}_stats.json'
        if sf.exists():
            out['stats'][a] = json.loads(sf.read_text())
    (C.OUT / 'token_read_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, v in out['comparisons'].items():
        print(name.ljust(20), '  '.join(f"{k}={v[k][0]:+.2f}[{v[k][1]:+.2f},{v[k][2]:+.2f}]" for k in ('full', 's0_full', 'previous_moved', 'archived_return', 'hud', 'lighting')),
              f"maxdiff={v['max_abs_diff_full']:.2e}")
    for a, o in out['reach'].items():
        print(a.ljust(9), o)
    for a, s in out['stats'].items():
        for lv, v in s.items():
            print(a.ljust(9), lv, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v['all'].items()},
                  'history', {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v['history'].items()},
                  'jaccard', round(v['neighbour_jaccard'], 3))


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
