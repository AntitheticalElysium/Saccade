"""Strict against inclusive tie routing at the drawn frame (PLAN.md), on the four-store weights in the canonical code.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261203_tie_rule.evaluate run | report
"""
import importlib
import json
import math
import sys
from pathlib import Path

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]

import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402

Q = importlib.import_module('artifacts.experiments.20261203_place_canonical.parity')
M, D, T3, TR, DEV, P = Q.M, Q.D, Q.T3, Q.TR, Q.DEV, Q.P
HERE = Path(__file__).resolve().parent
OUT = HERE / 'run'
LEVELS = (0, 2, 4, 6)


@torch.no_grad()
def ties(mem, seen, uid, ts, pos, valid, fixes):
    """The cells the strict rule leaves and the inclusive one routes: the best earlier match passes the null and equals
    the best of the last `recent` frames' sightings (PlaceMemory.route's scores, same code path). Per row: lane, time,
    world cell, donor cell, donor's first time, donor pose, the age of the donor pose's latest recent sighting, and
    whether a stored (written) visit of the donor pose glimpsed the donor cell, and whether a recent one did."""
    loc, lag, dev = mem.location, mem.window + 1, seen.device
    cells = loc.world.nonzero()[:, 0]
    out = []
    for b in range(len(seen)):
        e, q = seen[b][seen[b, :, 0] >= 0], valid[b].nonzero()[:, 0]
        if not len(e) or not len(q):
            continue
        poses, inv = torch.unique(e[:, [0, 2, 3]], dim=0, return_inverse=True)
        first = torch.full((len(poses),), torch.iinfo(torch.long).max, device=dev).scatter_reduce(0, inv, e[:, 1], 'amin')
        qu, qt, qp = uid[b, q], ts[b, q], pos[b, q]
        old = (poses[None, :, 0] == qu[:, None]) & (first[None] <= qt[:, None] - lag)
        near = (e[None, :, 0] == qu[:, None]) & (e[None, :, 1] < qt[:, None]) & (e[None, :, 1] >= qt[:, None] - mem.recent)
        recent = torch.zeros(len(q), len(poses), device=dev).index_add_(1, inv, near.float()) > 0
        has = old.any(-1)
        if not has.any():
            continue
        a, c = loc.sightings(loc.phase(qp[has])), loc.sightings(loc.phase(poses[:, 1:]))
        n = max(1, 2 ** 24 // (a.shape[0] * a.shape[1] * c.shape[1]))
        val, src = zip(*[(a.flatten(0, 1) @ c[u:u + n].flatten(0, 1).T / loc.W.shape[0]).unflatten(0, a.shape[:2])
                         .unflatten(-1, (-1, c.shape[1])).max(-1) for u in range(0, len(c), n)])
        val, src = torch.cat(val, -1), torch.cat(src, -1)
        best, donor = val.masked_fill(~old[has, None], -math.inf).max(-1)
        rival, rival_u = val.masked_fill(~recent[has, None], -math.inf).max(-1)
        i, d = ((best.double() > mem.null) & (best == rival)).nonzero(as_tuple=True)
        if not len(i):
            continue
        u, ru = donor[i, d], rival_u[i, d]
        frames = q[has][i]
        at_pose = lambda pose: e[(e[:, 0] == pose[0]) & (e[:, 2] == pose[1]) & (e[:, 3] == pose[2])]
        for k in range(len(i)):
            t, pose, s = int(frames[k]), poses[u[k]], int(cells[src[i[k], d[k], u[k]]])
            rpose, rs = poses[ru[k]], int(cells[src[i[k], d[k], ru[k]]])       # the recent sighting it ties with
            qtk = int(ts[b, t])
            stored = at_pose(pose)
            stored = stored[stored[:, 1] <= qtk - lag]
            rec = at_pose(rpose)
            rec = rec[(rec[:, 1] < qtk) & (rec[:, 1] >= qtk - mem.recent)]
            look = lambda rows, cell: any(cell in fixes[b].get((int(r[0]), int(r[1])), ()) for r in rows)
            out.append((b, t, int(cells[d[k]]), s, int(first[u[k]]), int(pose[1]), int(pose[2]),
                        qtk - int(rec[:, 1].max()), look(stored, s), look(rec, rs)))
    return out


def evaluate():
    assert __import__('os').environ.get('MAMBA_DETERMINISTIC') == '1'
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model, cfg_c = Q.canonical(saved, torch.load(Q.WEIGHTS, map_location='cpu', weights_only=False)['model'])
    model.eval()
    model.gaze_forecast = None
    den, place = model.denoiser, model.denoiser.place
    stash = {'f': {}, 'm': {}}
    solve_fn, chunk_fn = place.solve, place.chunk                       # the factors and slot values, kept
    place.solve = lambda s, *a: (lambda r: (stash['f'].__setitem__(s, r[2]), r)[1])(solve_fn(s, *a))
    place.chunk = lambda s, h, run: (lambda r: (stash['m'].__setitem__(s, r), r)[1])(chunk_fn(s, h, run))
    E_, sc = T3.CFG['eval'], cfg['edm']['shortcut']
    k = sc['k_max']
    eps = [e for e in D.load_split(cfg)['dev'] if e.T >= 256]
    eps = [eps[i] for i in np.random.default_rng(E_['seed']).choice(len(eps), size=E_['episodes'], replace=False)]
    streams = T3.PR.PosStreams(eps, Q.STREAMS, P, seed=E_['seed'], targets_offsets=D.frame_offsets(eps))
    spos, start = T3.AU.parts_from_dev(eps)
    labs = T3.label_tables(eps, start, place.window + 1, E_['reach'])
    sensor = cfg_c['memory']['sensor']
    micro = cfg['data']['accumulate_at_64']
    carry, cache = model.belief.initial(Q.STREAMS, DEV), torch.zeros_like(saved['cache'], device=DEV)
    record = model.record.zero(Q.STREAMS, DEV)
    state = place.empty(Q.STREAMS, P, DEV)
    fixes = [{} for _ in range(Q.STREAMS)]                               # per stream: (episode, time) -> glimpsed cells
    gen, noise_gen, rows_out, base = torch.Generator(device=DEV), torch.Generator(device=DEV), [], saved['state']['update']
    ctx = {}

    def evaluator(den_, x0, prev_action, memory, fix, episode, valid, *a, **kw):
        stash['f'].clear(), stash['m'].clear()
        run = place.run(ctx['state'], ctx['pos'], ctx['ts'], fix, episode, valid, P)
        M.place_context(den_, x0, prev_action, memory, fix, episode, valid, run, cfg_c, gen)
        ctx['new'] = run.next_state()
        if ctx['u'] <= E_['warm']:
            return torch.zeros_like(valid, dtype=torch.float32)
        rows = ties(place, run.seen, episode, ctx['ts'], ctx['pos'], valid, [fixes[r] for r in ctx['rows']])
        incl = {s: stash['m'][s].clone() for s in stash['m']}
        tie = np.zeros((*valid.shape, M.N), np.int8)                     # 0 none; bit 1 stored fine detail unseen
        age = np.zeros((*valid.shape, M.N), np.int8)                     # recently; ages 1..8 of the recent sighting
        if rows:
            r = torch.as_tensor([x[:7] for x in rows], device=DEV)
            key, group = torch.unique(r[:, [0, 1, 4]], dim=0, return_inverse=True)
            at = torch.full((len(key),), len(r), device=DEV).scatter_reduce(0, group, torch.arange(len(r), device=DEV), 'amin')
            lanes, counts = torch.unique_consecutive(key[:, 0], return_counts=True)
            ends = counts.cumsum(0).tolist()
            al = M.Aligned(r[:, 0], r[:, 1], r[:, 2], r[:, 3], group,
                           [(l, e_ - c_, e_) for l, c_, e_ in zip(lanes.tolist(), counts.tolist(), ends)], key[:, 1],
                           place.location.phase(r[at, 5:7]))
            with torch.autocast('cuda', enabled=False):
                for s in incl:
                    v = incl[s].unflatten(-1, (M.SLOTS, place.c))
                    v[al.lane, al.time, al.dst] = place.read(s, stash['f'][s], al)
            for b, t, dst, _, _, _, _, ag, stored, recent in rows:
                tie[b, t, dst] = 1 + 2 * (stored and not recent)
                age[b, t, dst] = ag
        reads = {'strict': run.reads, 'inclusive': {s: place.tokens(v, fix) for s, v in incl.items()}}
        epi, tsn = ctx['ep'], ctx['ts'].cpu().numpy()
        nB, L = valid.shape
        choices = [(b, t) for b in range(nB) for t in range(P + 2, L, E_['every']) if bool(valid[b, t]) and epi[b, t] >= 0]
        for a in range(0, len(choices), E_['subset']):
            ch = choices[a:a + E_['subset']]
            b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*ch))
            win = t_[:, None] + torch.arange(-P, 1, device=DEV)
            get = lambda z: z[b_[:, None], win]
            xw = [get(z) for z in x0]
            mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
            aux = (get(prev_action), mem_, get(fix), get(episode), get(valid))
            ee, tt = [int(epi[b, t]) for b, t in ch], [int(tsn[b, t]) for b, t in ch]
            res = {'ep': np.array(ee), 'ts': np.array(tt), 'tie': tie[tuple(zip(*ch))], 'age': age[tuple(zip(*ch))],
                   'kind': np.stack([labs[e]['kind'][q] for e, q in zip(ee, tt)]), 'errs': {}}
            for s in LEVELS:
                noise_gen.manual_seed(int(1_000_003 * ctx['u'] + 1009 * ctx['mi'] + 101 * a + s))
                noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
                sig = torch.full((len(ch), P + 1), sc['context_signal'], device=DEV, dtype=torch.long)
                sig[:, -1] = s
                frac = sig.float() / k
                bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))
                zn = tuple(((1 - bc(frac, a_)) * v + bc(frac, a_) * a_.float()).to(a_.dtype) for a_, v in zip(xw, noise))
                code = M.shortcut_code(sig, torch.full_like(sig, k.bit_length() - 1), k)
                for mode, rd in reads.items():
                    target = {i: torch.cat([get(reads['strict'][i])[:, :-1], get(r)[:, -1:]], 1) for i, r in rd.items()}
                    with torch.no_grad(), TR.autocast(DEV, cfg):
                        o = den(zn, (code, code), *aux, M.PlaceReads(place, target))
                    res['errs'][(mode, s)] = (
                        (o[0][:, -1].float() - xw[0][:, -1].float()).square().sum(-1).cpu().numpy(),
                        (o[1][:, -1].float() - xw[1][:, -1].float()).square().sum((-1, -2)).cpu().numpy(),
                        (o[2][:, -1].float() - xw[2][:, -1].float()).square().sum(-1).cpu().numpy())
            rows_out.append(res)
        return torch.zeros_like(valid, dtype=torch.float32)

    prev = M.shortcut_loss
    for u in range(1, E_['chunks'] + 1):
        chunk = streams.next(64)
        pos = Q.positions(chunk, eps, sensor)
        for b, t in zip(*np.nonzero(chunk['valid'])):
            fixes[b][(int(chunk['episode'][b, t]), int(chunk['ts'][b, t]))] = set(
                M.window(torch.as_tensor(chunk['fixation'][b, t])).tolist())
        boot = TR.bootstrap_rows(cfg, saved['world_seed'], base + u)
        for mi, rows in enumerate(np.array_split(np.arange(Q.STREAMS), micro)):
            gen.manual_seed(int(1_000_003 * u + 1009 * mi + 17))
            ctx.update(u=u, mi=mi, rows=rows, ep=chunk['ep_index'][rows], state={k_: v[rows] for k_, v in state.items()},
                       pos=torch.as_tensor(pos[rows], device=DEV), ts=torch.as_tensor(chunk['ts'][rows], device=DEV))
            M.shortcut_loss = evaluator
            try:
                with torch.no_grad():
                    out = TR.p1_losses(model, D.select(dict(chunk, position=pos), rows), M.carry_rows(carry, rows),
                                       cache[rows], None, cfg, boot[rows], base + u, None, record[rows], None)
            finally:
                M.shortcut_loss = prev
            M.place_put(state, rows, ctx['new'])
            M.carry_put(carry, rows, out[1])
            cache[rows], record[rows] = out[2], out[3]
        print('chunk', u, 'requests', sum(len(r['ep']) for r in rows_out), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k_: np.concatenate([r[k_] for r in rows_out]) for k_ in ('ep', 'ts', 'tie', 'age', 'kind')}
    for (mode, s) in rows_out[0]['errs']:
        for j, part in enumerate(('periphery', 'glimpse', 'lighting')):
            data[f'{mode}/{s}/{part}'] = np.concatenate([r['errs'][(mode, s)][j] for r in rows_out])
    np.savez(OUT / 'errors.npz', **data)


def report():
    """Paired inclusive minus strict per request, ramp-weighted over the levels, 95% episode bootstrap."""
    a = dict(np.load(OUT / 'errors.npz'))
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False, mmap=True)
    sc = saved['cfg']['edm']['shortcut']
    ramp = {s: sc['ramp'][0] * s / sc['k_max'] + sc['ramp'][1] for s in LEVELS}
    err = lambda mode, part: sum(ramp[s] * a[f'{mode}/{s}/{part}'] for s in LEVELS) / sum(ramp.values())
    pi, ps = err('inclusive', 'periphery'), err('strict', 'periphery')         # [R, 81]
    full = lambda m: err(m, 'periphery').sum(-1) + err(m, 'glimpse') + err(m, 'lighting')
    tie, age, kind = a['tie'], a['age'], a['kind']
    masks = {'tie_all': tie > 0, 'tie_fine_unseen_recently': tie == 3, 'tie_other': tie == 1,
             'tie_recent_1_4': (tie > 0) & (age >= 1) & (age <= 4), 'tie_recent_5_8': (tie > 0) & (age >= 5)}
    ep = a['ep']
    draws = np.random.default_rng(1203).integers(1 << 30, size=(6000, len(np.unique(ep))))
    out = {'requests': int(len(ep)), 'episodes': int(len(np.unique(ep))), 'cells': {}}
    for name, m in masks.items():
        out['cells'][name] = int(m.sum())
        kinds = np.bincount(kind[:, :T3.MAP][m[:, :T3.MAP]].astype(np.int64), minlength=4).tolist() if m.any() else None
        out[name] = {'inclusive_vs_strict_%': T3.paired((pi * m).sum(-1), (ps * m).sum(-1), ep, draws),
                     'kinds_previous_recent_archived_new': kinds}
    out['full_frame_%'] = T3.paired(full('inclusive'), full('strict'), ep, draws)
    (HERE / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    {'run': evaluate, 'report': report}[ARGS[0]]()
