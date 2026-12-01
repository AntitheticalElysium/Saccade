"""Does sharing the historical choice across queries drown the cells that need history? (Claude, 11-27; the user asked
for the separating test and warned that the frame score also sets the read's level against the null.)

Frozen C-800 control weights (`run/reserved_control/latest.pt`), Codex's DEV audit (`audit.py`, 2 guaranteed + 2 ranked,
same requests, noise and levels). Only the target frame is evaluated: C has no frame-to-frame attention, so its output
depends only on its own tokens, read and state inputs (checked by the `slice` arm against Codex's saved numbers).

Every arm reads with C's unchanged read: the frame score and age bias stay in every logit, so the level against the
null is the read's own. What changes is which frames each query may attend to. The pool is every eligible stored frame
(all frames before t - 2), not filtered for relevance. Each query reads the 2 guaranteed recent frames + 2 chosen
from the pool (4 frames and the null per query in every routed arm, so the softmax denominator is matched).

The choice uses one score in every arm: the query's own affinity (content incl. its time key, place, screen and kind),
without the bias column, as logsumexp over the frame's tokens, averaged over heads. Each query's affinities become a
softmax over the pool (one vote per query, Native Sparse Attention's group aggregation) and are summed over a group;
the group's top 2 are chosen. Arms differ only in the group:
    frame  one group of all 91 queries (one shared choice per frame)
    map    one group of the 62 map cells; the other queries grouped as in block (who drowns the history cells)
    block_mean  block, scored by compact keys: one mean-pooled key per stored frame (Mixture of Contexts' descriptor),
           i.e. the mean over the frame's tokens of the same logit instead of its logsumexp
    block_region  block, scored by 11 pooled keys per stored frame, one per region (DecMem: pooled features per block
           of a frame): the 9 map blocks, the other periphery tokens, lighting; frame score logsumexp over regions of
           (the region's mean logit + log its size)
    block  map cells in 9 blocks of neighbouring cells (3 columns x rows 0-1 / 2-3 / 4-6), the 19 other periphery
           tokens (HUD, the player's cell), the glimpse and the lighting query as their own groups
    cell   every query alone
References and checks:
    slice     the standard 2+2 pin, target frame only (must reproduce ctl800_r2_k4)
    entering  the pool path reading the entering rule's 2 (must match slice: checks the pool and the mask)
    dense     every pool frame for every query (reference: unmatched denominator)
Requests whose lane reset to a new episode later in the same chunk no longer have their history in the store; they
read the standard pin in every arm and are excluded from the comparisons.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_cache_free.granularity slice|entering|frame|block|cell|dense|summary
"""
import json
import os
import sys

import numpy as np
import torch

from . import audit as A
from . import cache_free as C
from .cache_free import FR, DEV

WEIGHTS = C.OUT / 'reserved_control' / 'latest.pt'
EVAL_WEIGHTS = C.OUT / os.environ['GRAN_WEIGHTS'] if 'GRAN_WEIGHTS' in os.environ else WEIGHTS   # other weights (tagged)
TAG = os.environ.get('GRAN_TAG', '')
ARMS = ('slice', 'entering', 'frame', 'map', 'block', 'cell', 'dense', 'block_mean', 'block_region')
SD = A.PA.SD
NQ = C.N + C.G + 1


def groups(mode, parts):
    """[n_groups, NQ] membership of the 91 queries (81 periphery positions, 9 glimpse, lighting)."""
    if mode == 'frame':
        return torch.ones(1, NQ, dtype=torch.bool, device=DEV)
    if mode == 'cell':
        return torch.eye(NQ, dtype=torch.bool, device=DEV)
    world = C.PL.tables(parts)['world'][:C.N].to(DEV)
    pos = torch.arange(C.N, device=DEV)
    band = torch.bucketize(pos // C.M.GRID, torch.tensor([2, 4], device=DEV), right=True)   # rows 0-1, 2-3, 4-6 (right=True)
    gid = torch.where(world, (pos % C.M.GRID) // 3 * 3 + band if mode == 'block' else 0, 9)   # map: one group of all map cells
    gid = torch.cat([gid, torch.full((C.G,), 10, device=DEV), torch.tensor([11], device=DEV)])
    return torch.nn.functional.one_hot(gid, 12).T.bool()


REGION = None                                                            # [N + 1] the region of each stored token


def router(mode, member, stash):
    def route(Qr, Kr, valid):
        b, t, k, n = valid.shape
        fok = valid.any(-1)                                              # [b, t, k]
        allow = torch.zeros(b, t, NQ, k, dtype=torch.bool, device=DEV)
        allow[..., :2] = fok[:, :, None, :2]                             # the 2 guaranteed recent frames
        cand = fok.clone(); cand[..., :2] = False
        if mode == 'dense':
            allow |= cand[:, :, None]
        elif mode == 'entering':
            allow[..., 2:4] |= cand[:, :, None, 2:4]                     # the pool's slots 2-3 are the entering rule's top 2
        else:
            with torch.autocast(device_type='cuda', enabled=False):
                R = 0
                for h in range(Qr.shape[3]):
                    if mode.endswith('_region'):                         # q . region-pooled keys, logsumexp over regions
                        oh = torch.nn.functional.one_hot(REGION, 11).float()                 # [n, 11]
                        w = valid.float()[..., None] * oh                                    # [b, t, k, n, 11]
                        cnt = w.sum(3)                                                       # [b, t, k, 11]
                        kr = torch.einsum('btkne,btknr->btkre', Kr[:, :, :, :, h].float(), w) / cnt.clamp(min=1)[..., None]
                        lg = torch.einsum('btqe,btkre->btqkr', Qr[:, :, :, h].float(), kr) + cnt.clamp(min=1).log()[:, :, None]
                        R = R + lg.masked_fill((cnt == 0)[:, :, None], -1e4).logsumexp(-1) / Qr.shape[3]
                        continue
                    if mode.endswith('_mean'):                           # q . mean-pooled key = mean of the token logits
                        v = valid.float()[..., None]
                        km = (Kr[:, :, :, :, h].float() * v).sum(3) / v.sum(3).clamp(min=1)   # [b, t, k, e]
                        R = R + torch.einsum('btqe,btke->btqk', Qr[:, :, :, h].float(), km) / Qr.shape[3]
                        continue
                    lg = torch.einsum('btqe,btkne->btqkn', Qr[:, :, :, h].float(), Kr[:, :, :, :, h].float())
                    R = R + lg.masked_fill(~valid[:, :, None], -1e4).logsumexp(-1) / Qr.shape[3]
                p = R.masked_fill(~cand[:, :, None], -torch.inf).softmax(-1).nan_to_num(0.)   # one vote per query
                S = torch.einsum('gq,btqk->btgk', member.float(), p).masked_fill(~cand[:, :, None], -1.)
                top = S.topk(2, -1).indices
                chosen = torch.zeros_like(S, dtype=torch.bool).scatter_(-1, top, True) & cand[:, :, None]
                allow |= torch.einsum('gq,btgk->btqk', member.float(), chosen.float()) > 0
                stash['chosen'] = chosen
        stash['allow'] = allow
        return allow
    return route


def main(mode):
    assert mode in ARMS
    stash, record = {}, []
    gen = {}
    fixed_original, interventions_original, load_original = A.fixed_fetch, A.interventions, C.load
    extend_original = C.extend_pin

    def extend_pin():                                                    # carry each request's lane, time and store generation
        extend_original()
        inner = FR.empty_pin
        def empty_pin(shape, k, nw, bd, dev=DEV):
            p = inner(shape, k, nw, bd, dev)
            for key in ('lane', 'tq', 'gen'):
                p[key] = torch.zeros(shape, dtype=torch.long, device=dev)
            return p
        FR.empty_pin = empty_pin
    C.extend_pin = extend_pin

    def fixed_fetch(mem, side, arm, reserve=4, strategy='entering', budget_probe=False, total=8):
        fetch = fixed_original(mem, side, arm, reserve, strategy, budget_probe, total)
        stash['mem'] = mem
        if not hasattr(mem, 'gran_reset'):
            reset = mem.reset
            def counted(lanes):
                for l in list(lanes):
                    gen[int(l)] = gen.get(int(l), 0) + 1
                return reset(lanes)
            mem.reset = mem.gran_reset = counted
        @torch.no_grad()
        def wrapped(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
            p = fetch(score, b, t, xq, belief, k, explore, g, unc_now)
            p['lane'], p['tq'] = b.clone(), t.clone()
            p['gen'] = torch.tensor([gen.get(int(l), 0) for l in b.tolist()], device=DEV)
            return p
        return wrapped

    def interventions(mem, swap, m):
        stash['active'] = True                                           # set just before the audited forward (after parity)
        return interventions_original(mem, swap, m)

    def load(arm='c', path=None):
        model, cfg, parts = load_original(arm, path)
        den = model.denoiser
        member = groups(mode.removesuffix('_mean').removesuffix('_region'), parts) if mode in ('frame', 'map', 'block', 'cell', 'block_mean', 'block_region') else None
        global REGION
        gid = groups('block', parts).float().argmax(0)[:C.N]             # the 81 periphery positions' groups (0-9)
        REGION = torch.cat([gid, torch.tensor([10], device=DEV)])        # + the lighting token
        cells = FR.relations(parts)['cells'].to(DEV)
        forward = den.forward

        def one(x, code, pa, memory, fix, episode, valid, pin, mot):
            den.place_input, den.motion_input = pin, mot
            return forward(x, code, pa, memory, fix, episode, valid)

        def pooled(pin1):
            """2 guaranteed recent + every eligible stored frame, for the target frames [n, 1, ...] of pin1."""
            lane, tq = pin1['lane'][:, 0], pin1['tq'][:, 0]
            total = 2 + max(int(tq.max()) - 2, 2)
            with torch.autocast(device_type='cuda', enabled=False):     # as the audit's own fetch: positions in fp32
                p = C.fetcher(stash['mem'], 2, 'entering', total)(den.mem_score, lane, tq, pin1['xq'][:, 0].float(), pin1['belief'][:, 0].float(), total)
            out = {key: v[:, None] for key, v in p.items()}
            out['lane'], out['tq'] = pin1['lane'], pin1['tq']
            same = (out['frames'][:, 0, :4] == pin1['frames'][:, 0, :4]) | ~pin1['fok'][:, 0, :4]
            stash['match'] = same.all(-1).cpu()
            return out

        def wrapped(x, code, pa, memory, fix, episode, valid):
            if not stash.pop('active', False):
                return forward(x, code, pa, memory, fix, episode, valid)
            pin, mot = den.place_input, den.motion_input
            last = lambda v: v[:, -1:]
            args = (tuple(map(last, x)), tuple(map(last, code)), last(pa), tuple(map(last, memory)), last(fix), last(episode), last(valid))
            pin1 = {key: v[:, -1:] for key, v in pin.items()}
            lane = pin1['lane'][:, 0]
            ok = torch.tensor([int(gv) == gen.get(int(l), 0) for l, gv in zip(lane.tolist(), pin1['gen'][:, 0].tolist())], device=DEV)
            rec = {'tq': pin1['tq'][:, 0].cpu().numpy(), 'poolable': ok.cpu().numpy()}
            try:
                if mode == 'slice' or not bool(ok.any()):
                    out = one(*args, pin1, mot[:, -1:])
                else:
                    den.history_trace = None                             # Codex's trace assumes four slots
                    out = list(one(*args, pin1, mot[:, -1:]))            # the standard read (kept for unpoolable requests)
                    parts_ = []
                    for rows in torch.nonzero(ok)[:, 0].split(8):            # 8 requests at a time (memory); rows are independent
                        sub = lambda v: v[rows]
                        pool = pooled({key: sub(v) for key, v in pin1.items()})
                        den.history_routing, den.history_gran_diag = router(mode, member, stash), {}
                        try:
                            po = one(*(tuple(map(sub, a)) if isinstance(a, tuple) else sub(a) for a in args), pool, sub(mot[:, -1:]))
                        finally:
                            den.history_routing = None
                        for o, v in zip(out, po):
                            o[rows] = v
                        with torch.autocast(device_type='cuda', enabled=False):
                            d_ = diagnostics(pool, rows, den.history_gran_diag['null'], stash['allow'], cells)
                        d_['match'] = stash['match'].numpy()
                        parts_.append(d_)
                        den.history_gran_diag = None
                    out = tuple(out)
                    rec.update({key: np.concatenate([d_[key] for d_ in parts_]) for key in parts_[0]})
            finally:
                den.place_input, den.motion_input = pin, mot
            record.append(rec)
            return out

        def diagnostics(pool, rows, null, allow, cells):
            mem = stash['mem']
            lane, tq, xq = pool['lane'][:, 0], pool['tq'][:, 0], pool['xq'][:, 0]
            Fm = max(int(tq.max()), 1)
            cov, _ = SD.cover_of(mem, lane, tq, xq, Fm)                  # [n, Fm, nW]
            kind, age = SD.kinds_of(cov, tq)
            ids, fok = pool['frames'][:, 0].clamp(max=Fm - 1), pool['fok'][:, 0]
            shows = cov.gather(1, ids[..., None].expand(-1, -1, cov.shape[-1])) & fok[..., None]   # [n, k, nW]
            aw = allow[:, 0][:, cells]                                   # [n, nW, k] the world cells' own queries
            covered = (aw & shows.transpose(1, 2)).any(-1)
            archived = (kind == 1) & (age > 4)
            fam = {'previous': kind == 0, 'archived': archived, 'new': kind == 2}
            nw = null[:, cells.cpu()]
            out = {'rows': rows.cpu().numpy(), 'archived': archived.sum(-1).cpu().numpy(),
                   'archived_covered': (archived & covered).sum(-1).cpu().numpy(),
                   'distinct_frames': allow[:, 0].any(1).sum(-1).cpu().numpy(), 'pool': fok.sum(-1).cpu().numpy()}
            if 'token_keep' in stash:
                rel = FR.relations(mem.p)
                dx = mem.dec(xq)[:, None] - mem.dec(mem.TH[lane[:, None], ids])
                q = (dx / C.PL.WIDTH).round().long() - rel['lo']
                inside = (q >= 0).all(-1) & (q < rel['span']).all(-1)
                safe = torch.minimum(q.clamp_min(0), rel['span']-1)
                row = rel['lut'][safe[...,0],safe[...,1]]
                cmap=rel['cmap'][row.clamp_min(0)].masked_fill(~(inside & (row>=0) & fok)[...,None],-1)
                nW=len(cells)
                # Invert each view relation to find the matching source token for
                # each true target cell. The extra output column absorbs invalid mappings.
                source=torch.full((*ids.shape,nW+1),-1,device=DEV,dtype=torch.long)
                si=torch.arange(cmap.shape[-1],device=DEV).expand_as(cmap)
                source.scatter_(-1,torch.where(cmap>=0,cmap,nW),si)
                source=source[:,:,:nW].transpose(1,2)
                selected=stash['token_keep'][:,cells].gather(-1,source.clamp_min(0)[...,None]).squeeze(-1)
                token_hit=((source>=0)&selected).any(-1)
                out['archived_token_covered']=(archived & token_hit).sum(-1).cpu().numpy()
                out['old_tokens_per_query']=stash['token_keep'][:,:,2:].sum((2,3)).float().mean(1).cpu().numpy()
                if stash.get('stress',False):
                    early=torch.arange(Fm,device=DEV)[None]<(tq[:,None]-2)
                    eligible=(cov&early[...,None]).any(1)
                    out['stress_eligible']=eligible.sum(-1).cpu().numpy()
                    out['stress_frame_covered']=(covered&eligible).sum(-1).cpu().numpy()
                    out['stress_token_covered']=(token_hit&eligible).sum(-1).cpu().numpy()
            for key, m in fam.items():
                out['null_' + key] = (nw * m.cpu()).sum(-1).numpy(); out['n_' + key] = m.sum(-1).cpu().numpy()
            out['null_hud'] = null[:, :C.N][:, ~C.PL.tables(mem.p)['world'][:C.N].cpu()].mean(-1).numpy()
            out['null_lighting'] = null[:, -1].numpy()
            if member is not None:                                       # what each group picked (the user: which frames, how different)
                ch = stash['chosen'][:, 0]                               # [n, G, k]
                val, slot = ch.float().topk(2, -1)                       # its (up to) 2 picks
                pid = torch.where(val > 0, ids.gather(1, slot.flatten(1)).view_as(slot), -1)   # [n, G, 2] frame ids
                th = mem.TH[lane[:, None, None], pid.clamp(min=0)]
                dx = (mem.dec(xq)[:, None, None] - mem.dec(th)) / C.PL.WIDTH * (pid >= 0)[..., None]   # [n, G, 2, 2] cells
                gw = member[:, cells].float()                            # [G, nW]
                pshow = torch.einsum('ngk,nkw->ngw', ch.float(), shows.float()) > 0   # cells shown by the group's picks
                recent = shows[:, :2].any(1)                             # [n, nW] cells the 2 recent frames show
                out.update(pick_ids=pid.flatten(1).cpu().numpy(), pick_dx=dx.flatten(1).cpu().numpy(),
                           g_cells=gw.sum(-1)[None].expand(len(pid), -1).cpu().numpy(),
                           g_shown=(pshow.float() * gw).sum(-1).cpu().numpy(),
                           g_recent=(recent.float()[:, None] * gw).sum(-1).cpu().numpy(),
                           g_arch=(archived.float()[:, None] * gw).sum(-1).cpu().numpy(),
                           g_arch_shown=((archived & covered).float()[:, None] * gw * pshow.float()).sum(-1).cpu().numpy())
            return out

        den.forward = wrapped
        return model, cfg, parts

    A.fixed_fetch, A.interventions, C.load = fixed_fetch, interventions, load
    try:
        A.audit('c', EVAL_WEIGHTS, f'gran_{mode}{TAG}', reserve=2, strategy='entering', total=4)
    finally:
        A.fixed_fetch, A.interventions, C.load, C.extend_pin = fixed_original, interventions_original, load_original, extend_original
    save(mode, record)


def save(mode, record):
    """Level-ordered calls (4 per subset): keep level 0's diagnostics and every call's alignment."""
    lv = len(A.PA.LEVELS)
    tq = np.concatenate([r['tq'] for r in record[::lv]])
    ok = np.concatenate([r['poolable'] for r in record[::lv]])
    saved = np.load(C.OUT / f'gran_{mode}{TAG}.npz')
    assert np.array_equal(tq, saved['time']), 'request order differs from the audit file'
    out = {'time': tq, 'poolable': ok}
    if mode != 'slice':
        for li in range(lv):
            calls = record[li::lv]
            for key in sorted({k for r in calls for k in r} - {'tq', 'poolable', 'rows'}):
                full = []
                width = next(np.shape(r[key])[1:] for r in calls if key in r)
                for r in calls:
                    v = np.full((len(r['tq']), *width), np.nan)
                    if key in r:
                        v[r['rows']] = r[key]
                    full.append(v)
                out[f'L{A.PA.LEVELS[li]}_{key}'] = np.concatenate(full)
    np.savez(C.OUT / f'gran_{mode}{TAG}_diag.npz', **out)
    print('saved diagnostics', mode, len(tq), 'poolable', int(ok.sum()), flush=True)


def summary():
    """Paired by request on the poolable requests, episode bootstrap; each arm against the pool-path entering read."""
    load = lambda m: (np.load(C.OUT / f'gran_{m}.npz'), np.load(C.OUT / f'gran_{m}_diag.npz'))
    rows = {m: load(m) for m in ARMS if (C.OUT / f'gran_{m}_diag.npz').exists()}
    ok = rows['slice'][1]['poolable'].astype(bool)
    ep = rows['slice'][0]['ep']
    for m, (a, d) in rows.items():
        assert np.array_equal(a['ep'], ep) and np.array_equal(d['poolable'].astype(bool), ok), m
    eps, group = np.unique(ep[ok], return_inverse=True)
    ids = np.random.default_rng(1128).integers(len(eps), size=(2000, len(eps)))
    keys = ('full', 's0_full', 'previous_still', 'previous_moved', 'archived_return', 'recent_return', 'new', 'hud', 'glimpse', 'lighting')

    def ratio(x, y):
        dd, bb = np.bincount(group, weights=(x - y)[ok]), np.bincount(group, weights=y[ok])
        draws = 100 * dd[ids].sum(1) / bb[ids].sum(1).clip(1e-12)
        return [round(100 * dd.sum() / bb.sum(), 3), *np.quantile(draws, (.025, .975)).round(3).tolist()]
    out = {'requests': int(ok.sum()), 'episodes': len(eps), 'comparisons': {}, 'diagnostics': {}}
    pairs = [(m, 'entering') for m in ('frame', 'map', 'block', 'cell', 'dense', 'block_mean', 'block_region')] + [('block_region', 'block')] + [('map', 'frame'), ('block', 'map'), ('block', 'frame'), ('cell', 'frame'), ('cell', 'block'), ('block_mean', 'block'), ('block_mean', 'map'), ('entering', 'slice')]
    for x, y in pairs:
        if x in rows and y in rows:
            out['comparisons'][f'{x} vs {y}'] = {k: ratio(rows[x][0]['intact/' + k], rows[y][0]['intact/' + k]) for k in keys}
    for m, (a, d) in rows.items():
        if m == 'slice':
            continue
        o = {}
        for lv in A.PA.LEVELS:
            g = lambda key: np.nan_to_num(d[f'L{lv}_{key}'][ok])
            o[str(lv)] = {'archived_coverage': float(g('archived_covered').sum() / g('archived').sum()),
                          'distinct_frames': float(g('distinct_frames').mean()), 'pool': float(g('pool').mean()),
                          **{f'null_{f}': float(g(f'null_{f}').sum() / g(f'n_{f}').sum()) for f in ('previous', 'archived', 'new')},
                          'null_hud': float(g('null_hud').mean()), 'null_lighting': float(g('null_lighting').mean())}
        out['diagnostics'][m] = o
    (C.OUT / 'granularity.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, v in out['comparisons'].items():
        print(name.ljust(20), '  '.join(f"{k}={v[k][0]:+.2f}[{v[k][1]:+.2f},{v[k][2]:+.2f}]" for k in ('full', 's0_full', 'previous_moved', 'archived_return', 'hud', 'lighting')))
    for m, o in out['diagnostics'].items():
        print(m.ljust(9), ' | '.join(f"L{lv}: cov {v['archived_coverage']:.3f} frames {v['distinct_frames']:.1f} null prev/arch/new {v['null_previous']:.3f}/{v['null_archived']:.3f}/{v['null_new']:.3f}" for lv, v in o.items()))


if __name__ == '__main__':
    summary() if sys.argv[1] == 'summary' else main(sys.argv[1])
