"""The past-glimpse route fine-tuned into P1.5 (PLAN.md): physical tokens read the earlier frames' glimpse keys in the
temporal layers (saccade denoiser.past_glimpses). The recipe is 20261202_eye_finetune's matched continuation (its
'chooser' arm: P1.5's chooser, streams, losses, seeds and optimizer moments); the route is the only change.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261203_past_glimpse_route.route
        train <updates> [off] [smoke]   the arm (route on unless 'off'); smoke: every update logged, no checkpoints
        credit_timing <updates>         route on, smoke, with one extra no-gradient G1 forward per microbatch, timed
        monitor <ckpt|start> <label> [off]
        readout <ckpt|start> <label> [off] [smoke]
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                                                  # the imported runners parse arguments at import
E = importlib.import_module('artifacts.experiments.20261202_eye_finetune.eye')
A = importlib.import_module('artifacts.experiments.20261203_eye_evidence_cpu.analyse')
M, D, TR, C, DEV = E.M, E.D, E.TR, E.C, E.DEV
HERE = Path(__file__).resolve().parent
OUT = HERE / 'run'
WIN = C.WIN.numpy()
MAP_WINDOWS = np.flatnonzero((WIN < 63).all(-1))
HUD_WINDOW = int(np.flatnonzero((C.CENTRES.numpy() == [7, 1]).all(1))[0])   # Codex's panel (20261203_eye_evidence_cpu)
K_AHEAD, BATCH = 4, 64


def set_route(model, on):
    for blk in model.denoiser.blocks:
        blk.past = blk.temporal and on


def train(updates, on=True, smoke=False):
    E.OUT = OUT / ('route' if on else 'off')
    build = E.T3.build

    def routed(*a, **k):
        out = build(*a, **k)
        set_route(out[0], on)
        return out
    E.T3.build = routed
    E.train('chooser', updates, smoke)


def credit_timing(updates):
    """The eye credit's extra pass priced: one more G1 forward over each microbatch's chunk, without gradient, timed
    beside the update (its draws are extra, so this run's losses are not the arm's)."""
    original, times = M.shortcut_loss, []

    def timed(*a, **k):
        torch.cuda.synchronize()
        tick = time.time()
        with torch.no_grad():
            original(*a, **k)
        torch.cuda.synchronize()
        times.append(time.time() - tick)
        return original(*a, **k)
    M.shortcut_loss = timed
    train(updates, True, True)
    (OUT / 'route' / 'credit_times.json').write_text(json.dumps(times) + '\n')


def load(weights, on):
    model, cfg, _ = E.load(weights)
    set_route(model, on)
    return model, cfg


def monitor(weights, label, on):
    model, cfg = load(weights, on)
    result = TR.monitor(model, cfg, D.load_split(cfg)['monitor'], E.CFG['eval']['monitor_windows'])
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'monitor_{label}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(label, json.dumps({k: result[k] for k in ('g1', 'g1_by_level', 'windows')}), flush=True)


def probes(grids, e, length):
    """Episode e's probes (t, window, kind 0 uniform / 1 HUD / 2 the map window covering most creatures) and its
    uniform fixations."""
    rng = np.random.default_rng([120330, e])
    fix = C.CENTRES[rng.integers(49, size=length)].numpy()
    out = []
    for t in range(16, length - K_AHEAD - 1, 8):
        count = (grids[e]['grid'][t].reshape(-1) > 0)[WIN[MAP_WINDOWS]].sum(-1)
        out += [(t, int(rng.integers(49)), 0), (t, HUD_WINDOW, 1)]
        if count.max() > 0:
            out.append((t, int(MAP_WINDOWS[count.argmax()]), 2))
    return out, fix


@torch.no_grad()
def episode(model, cfg, eps, e, fix, L):
    """One episode's frames, percepts at its uniform fixations, spatial record and percept embeddings, computed once:
    P1.5's record never reads the glimpse (no fovea modes), so every probe shares them."""
    assert not model.record.fovea, "P1.5's periphery-only record; a fovea record would differ per probe"
    c = TR.tensors(D.gather(eps, [[(e, 1, j, *fix[j]) for j in range(L)]]), DEV)
    with TR.autocast(DEV, cfg):
        obs = model.perception(c['frames'], c['fixation'])
        rin, rst = model.record.scan(model.record.input(obs.p, obs.g, obs.fix), c['first'], model.record.zero(1, DEV))
        emb = model.belief.percept_embed(obs, rst)
    return dict(c=c, obs=obs, rin=rin, rst=rst, emb=emb)


@torch.no_grad()
def batch(model, cfg, ep, rows, repeat):
    """Paired forecasts for a batch of one episode's probes (rows: (t, window, kind)). Returns the squared errors of
    the periphery codes [n, branches, k, 81] and the lighting [n, branches, k] (branches in the order of `names`) and,
    when not `repeat`, the native sampler at t + 1 [n, branches, 2]: its map error and the error of the pixels TSP
    draws from it in the probe's window."""
    den, perc, n = model.denoiser, model.perception, len(rows)
    c, obs = ep['c'], ep['obs']
    b, ts = torch.arange(n, device=DEV), torch.as_tensor([r[0] for r in rows], device=DEV)
    w = torch.as_tensor([r[1] for r in rows], device=DEV)
    f = C.CENTRES.to(DEV)[w]
    one = lambda z, j: z[0, ts + j]                                      # the episode's frame t + j, per probe
    at = lambda z, j: z[b, ts + j][:, None] if z.shape[0] == n else one(z, j)[:, None]
    looked = (0, 1) if repeat else (0,)
    fixn = c['fixation'].expand(n, -1, -1).clone()
    for j in looked:
        fixn[b, ts + j] = f
    with TR.autocast(DEV, cfg):
        crops = {j: M.crop(one(c['frames'], j), f) for j in (0, 1)}
        sharp = {j: E.fovea(perc, crops[j]) for j in looked}
        blur = {j: E.fovea(perc, E.blurred_crop(crops[j], perc.acuity)) for j in looked}

        def glimpses(choice):                                            # choice: per looked frame, sharp or blurred
            g = obs.g.expand(n, -1, -1, -1).clone()
            for j, kind in zip(looked, choice):
                g[b, ts + j] = (sharp if kind == 'f' else blur)[j]
            return g

        def belief(choice):                                              # (memory tokens, record read, predicted belief)
            emb = ep['emb'].expand(n, -1, -1).clone()
            for j, kind in zip(looked, choice):
                emb[b, ts + j] = model.belief.percept_embed(
                    M.Percept(one(obs.p, j), (sharp if kind == 'f' else blur)[j], one(obs.v, j), f), one(ep['rst'], j))
            y, _ = model.belief(model.belief.tokens(emb, *(c[k].expand(n, -1) for k in ('reward', 'terminated', 'action'))),
                                model.belief.initial(n, DEV))
            bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
            return model.belief.memory(bp), ep['rin'], bp
        if repeat:                                                       # (glimpse at t, at t + 1); the belief held
            names = ('ff', 'fb', 'bf', 'bb')
            gl, held = {k: glimpses(k) for k in names}, belief('ff')
            mems = {k: held for k in names}
        else:                                                            # sharp; blurred with the belief held; blurred
            names = ('fine', 'route', 'total')                           # with the belief following
            gl = {'fine': glimpses('f'), 'route': glimpses('b')}
            gl['total'] = gl['route']
            mems = {'fine': belief('f'), 'total': belief('b')}
            mems['route'] = mems['fine']
        ladder, e_step, _ = M.shortcut_ladder(cfg)
        code = torch.full((n, 1), M.shortcut_code(ladder[0][0], e_step, den.k_max), device=DEV)
        shapes = [obs.p.shape[2:], obs.g.shape[2:], obs.v.shape[2:]]
        cells = torch.as_tensor(WIN, device=DEV)[w]
        pix = M.cell_pixels(crops[1]).float() / 127.5 - 1               # the probe's window at t + 1
        allc, side = torch.arange(M.N, device=DEV).expand(n, -1), c['frames'].shape[-2] // 9
        full = lambda j: one(c['frames'], j).reshape(n, 9, side, 9, side, 3).transpose(2, 3).reshape(n, M.N, -1)
        drawn_nll = lambda bp, p, v, j: M.pixel_nll(*model.pixels(model.tsp.predict(bp, p, v, allc), v, allc), full(j)).mean(-1)
        errs_p, errs_v, native, errs_d, errs_r = [], [], [], [], []
        for name in names:
            g, mem = gl[name], mems[name]
            memory = lambda j: (at(mem[0], j), at(mem[1], j))
            frame = lambda j: (at(obs.p, j), at(g, j), at(obs.v, j))
            gen = torch.Generator(device=DEV).manual_seed(120331 + int(ts[0]))   # common draws across the branches
            cache = den.new_cache()
            for j in range(-8, 1):
                cache = M.context_pass(den, frame(j), at(c['prev_action'], j), memory(j), at(fixn, j), cache, cfg, gen)
            ep_, ev_, ed_, er_ = [], [], [], []
            for j in range(1, K_AHEAD + 1 + repeat):
                noise = (torch.randn((n, 1, *shapes[0]), device=DEV, generator=gen),
                         torch.zeros((n, 1, *shapes[1]), device=DEV),
                         torch.randn((n, 1, *shapes[2]), device=DEV, generator=gen))
                if j == 1 and not repeat:
                    for seed in (120332, 120333):
                        x = M.sample(den, shapes, at(c['prev_action'], 1), memory(1), at(fixn, 1), cache, cfg,
                                     torch.Generator(device=DEV).manual_seed(seed))
                        drawn = model.pixels.mean(model.tsp.predict(at(mem[2], 1)[:, 0], x[0][:, 0], x[2][:, 0], cells))
                        native.append(torch.stack([(x[0][:, 0].float() - at(obs.p, 1)[:, 0].float()).square().mean(-1)[:, :63].mean(-1),
                                                   (drawn.float() - pix).square().mean((-1, -2))], -1))
                out, _ = den.step(noise, code, at(c['prev_action'], j), memory(j), at(fixn, j), cache)
                ep_.append((out[0][:, 0].float() - at(obs.p, j)[:, 0].float()).square().mean(-1))
                ev_.append((out[2][:, 0].float() - at(obs.v, j)[:, 0].float()).square().mean(-1))
                bpj = at(mem[2], j)[:, 0]                                # C: TSP's full-resolution drawing of every
                ed_.append(drawn_nll(bpj, out[0][:, 0], out[2][:, 0], j))  # cell from the forecast coarse frame, and
                er_.append(drawn_nll(bpj, at(obs.p, j)[:, 0], at(obs.v, j)[:, 0], j))   # from the real one (the ceiling)
                cache = M.context_pass(den, frame(j), at(c['prev_action'], j), memory(j), at(fixn, j), cache, cfg, gen)
            errs_p.append(torch.stack(ep_, 1))
            errs_v.append(torch.stack(ev_, 1))
            errs_d.append(torch.stack(ed_, 1))
            errs_r.append(torch.stack(er_, 1))
    res = {k: torch.stack(v, 1).cpu().numpy() for k, v in (('p', errs_p), ('v', errs_v), ('tsp', errs_d), ('tsp_real', errs_r))}
    if native:
        res['native'] = torch.stack(native).reshape(len(names), 2, n, 2).mean(1).transpose(0, 1).cpu().numpy()
    return res


def labels_of(sub, grids, offsets, e, rows, ahead):
    """Per probe: night, the window's occupied unmoved creature cells for k = 1..ahead [n, ahead, 81], the HUD
    counters (health, food, drink) and the player unchanged from t to t + k [n, ahead] (Codex's definitions)."""
    g, pos, body = grids[e]['grid'].reshape(-1, 63), grids[e]['pos'], grids[e]['body'][:, :3]
    night, occ, same = [], np.zeros((len(rows), ahead, 81), bool), np.zeros((len(rows), ahead), bool)
    for i, (t, w, _) in enumerate(rows):
        night.append(sub['s_light'][offsets[e] + t] < 0.5)
        for k in range(1, ahead + 1):
            still = np.array_equal(pos[t], pos[t + k])
            stable = np.r_[(g[t] > 0) & (g[t] == g[t + k]) & still, np.zeros(18, bool)]
            occ[i, k - 1, WIN[w]] = stable[WIN[w]]
            same[i, k - 1] = still and np.array_equal(body[t], body[t + k])
    return np.array(night), occ, same


def readout(weights, label, on, smoke=False):
    model, cfg = load(weights, on)
    sub, eps, grids, offsets, length = E.readout_panel(cfg, smoke)
    if smoke:
        length = 48
    out = {False: [], True: []}
    for e in range(len(eps)):
        rows, fix = probes(grids, e, length)
        ep = episode(model, cfg, eps, e, fix, max(r[0] for r in rows) + K_AHEAD + 2)
        for repeat in (False, True):
            for a in range(0, len(rows), BATCH):
                part = rows[a:a + BATCH]
                res = batch(model, cfg, ep, part, repeat)
                night, occ, same = labels_of(sub, grids, offsets, e, part, K_AHEAD + 1)
                res.update(ep=np.full(len(part), e), t=np.array([r[0] for r in part]), w=np.array([r[1] for r in part]),
                           kind=np.array([r[2] for r in part]), night=night, occ=occ, same=same)
                out[repeat].append(res)
        print(label, 'episode', e + 1, len(eps), 'probes', len(rows), f'{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB',
              flush=True)
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    for repeat, parts in out.items():
        z = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
        np.savez(OUT / 'eval' / f'readout_{label}{"_repeat" if repeat else ""}.npz', **z)
    summary = summarise(label)
    (OUT / 'eval' / f'readout_{label}.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(label, json.dumps(summary['coarse']['route_used']), flush=True)


def summarise(label):
    """PLAN's readings 1-3 from the saved per-probe errors (paired, episode bootstrap), for the coarse frame (B: the
    periphery codes' squared error) and TSP's full-resolution drawing of every cell from it (C: nats per RGB value)."""
    with np.load(OUT / 'eval' / f'readout_{label}.npz') as f:
        z = dict(f)
    with np.load(OUT / 'eval' / f'readout_{label}_repeat.npz') as f:
        r = dict(f)
    panel, pr = A.Panel(z['ep']), A.Panel(r['ep'])
    cellmean = lambda x, m: np.where(m.any(-1), (x * m).sum(-1) / np.maximum(m.sum(-1), 1), np.nan)
    window = lambda w: np.eye(81, dtype=bool)[WIN[w]].any(1)
    win, rwin = window(z['w']), window(r['w'])
    mapc = np.r_[np.ones(63, bool), np.zeros(18, bool)]
    out = {}
    for metric, name_ in (('p', 'coarse'), ('tsp', 'drawn')):
        x, y, o = z[metric], r[metric], {'route_used': {}, 'credit': {}, 'habituation': {}}
        for br, j in (('route', 1), ('total', 2)):
            for k in range(K_AHEAD):
                f_, b_ = x[:, 0, k], x[:, j, k]
                groups = {'night_creature_cells': (cellmean(f_, z['occ'][:, k]), cellmean(b_, z['occ'][:, k]), (z['kind'] == 2) & z['night']),
                          'uniform_window_cells': (cellmean(f_, win), cellmean(b_, win), z['kind'] == 0),
                          'hud_window_cells_unchanged': (cellmean(f_, win), cellmean(b_, win), (z['kind'] == 1) & z['same'][:, k]),
                          'map_all_probes': (f_[:, mapc].mean(-1), b_[:, mapc].mean(-1), np.ones(len(f_), bool))}
                o['route_used'][f'{br}_k{k + 1}'] = {g: panel.paired(a, b, m) for g, (a, b, m) in groups.items()}
            fs, bs = x[:, 0].mean((-1, -2)), x[:, j].mean((-1, -2))         # all 81 cells, k = 1..4
            o['credit'][br] = {f'{kn}_{period}': panel.paired(fs, bs, (z['kind'] == kind) & (z['night'] == (period == 'night')))
                               for kind, kn in enumerate(('uniform', 'hud', 'creature')) for period in ('day', 'night')}
        after = lambda a, b: (y[:, a, 1:] - y[:, b, 1:]).mean((-1, -2))       # frames t + 2..t + 5, all cells
        wcred = lambda a, b: cellmean((y[:, a, 1:] - y[:, b, 1:]).mean(1), rwin)
        for g, m in {'all': np.ones(len(y), bool), 'uniform': r['kind'] == 0, 'creature_night': (r['kind'] == 2) & r['night'],
                     'hud_unchanged': (r['kind'] == 1) & r['same'][:, 0]}.items():   # t + 1's look after sharp / blurred t
            o['habituation'][g] = {'all_cells': pr.paired(after(1, 0), after(3, 2), m),
                                   'window_cells': pr.paired(wcred(1, 0), wcred(3, 2), m)}
        out[name_] = o
    every = np.ones(len(z['ep']), bool)
    out['native'] = {br: {'map': panel.paired(z['native'][:, 0, 0], z['native'][:, j, 0], every),
                          'drawn_window_night_creature': panel.paired(z['native'][:, 0, 1], z['native'][:, j, 1],
                                                                      (z['kind'] == 2) & z['night'])}
                     for br, j in (('route', 1), ('total', 2))}
    out['drawn_ceiling'] = {                                             # TSP from the real coarse frame
        'route_with_real_coarse': panel.paired(z['tsp_real'][:, 0].mean((-1, -2)), z['tsp_real'][:, 1].mean((-1, -2)), every),
        'total_with_real_coarse': panel.paired(z['tsp_real'][:, 0].mean((-1, -2)), z['tsp_real'][:, 2].mean((-1, -2)), every),
        'forecast_minus_real_coarse_sharp': panel.paired(z['tsp_real'][:, 0].mean((-1, -2)), z['tsp'][:, 0].mean((-1, -2)), every)}
    return out


if __name__ == '__main__':
    cmd, rest = ARGS[0], ARGS[1:]
    if cmd == 'train':
        train(int(rest[0]), 'off' not in rest, 'smoke' in rest)
    elif cmd == 'credit_timing':
        credit_timing(int(rest[0]))
    elif cmd == 'monitor':
        monitor(rest[0], rest[1], 'off' not in rest)
    elif cmd == 'readout':
        readout(rest[0], rest[1], 'off' not in rest, 'smoke' in rest)
    elif cmd == 'summarise':
        print(json.dumps(summarise(rest[0]), indent=1))
