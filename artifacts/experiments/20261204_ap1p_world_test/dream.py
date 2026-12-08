"""AP1-P's world under long self-fed rollouts, the demo's condition (the user, 12-04: is it good enough for the demo;
test longer rollouts). The loop is the 12-02 interactive-dream probe's (20261202_interactive_dream/probe.py `step`,
itself the T3 dream replay's): the sampler with a uniform look drawn between its two stages (AP1-P trained under
uniform looks), the context commit, the record, the outcome (reward and termination sampled), the belief; the display
decode is TSP's mean on all 81 cells with the fovea reconstruction over the look's window, as uint8.

Arms (HORIZON self-fed frames each, DEV games, the denoiser's context = the last CONTEXT real frames, the belief and
record = the whole real past):
  open_start   from each game's first CONTEXT frames (the intro, as the demo starts), the recorded keys
  walker_start from each level-1 game's first CONTEXT frames, keys from the corpus's own walker player (generator
               worker.js `walk`: random turns at junctions, rarely reversing) reading Pac-Man's tile off each dreamed frame
  open_mid     from a play frame at least 600 frames in, the recorded keys
  replay       open_start's games, the real frames over the same window decoded the same way (teacher-forced: the
               decoder's ceiling and the judge's calibration on decoded frames)
Writes run/<arm>.npy (the decoded frames [games, HORIZON, 288, 288, 3] uint8, memory-mapped: decoded frames barely
compress) and run/<arm>.npz: keys, looks, sampled reward / termination, and the games' (episode index, start frame).

    python -m artifacts.experiments.20261204_ap1p_world_test.dream ARM [HORIZON]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as TR
from . import judge as J

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORLD = os.environ.get('WORLD', '20261203_ap1_pacman')                 # the run read: AP1-P, or 20261204_ap1_pacman_v2
CKPT = ROOT / 'artifacts/experiments' / WORLD / 'run/world/ckpt_10.pt'   # update 7,813, 12.8 M frames
OUT = HERE / 'run' if WORLD == '20261203_ap1_pacman' else CKPT.parents[1]   # another world's readings: in its own run
DEV = torch.device('cuda')
CONTEXT = 16
HORIZON = 2048


def load():
    saved = torch.load(CKPT, map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    return model.eval(), cfg


def display(model, bp, p, g, v, fix):
    """TSP's mean on every cell, the fovea reconstruction over the look's window -> uint8 [B, 288, 288, 3]."""
    allc = torch.arange(M.N, device=DEV).expand(len(p), -1)
    full = model.pixels.mean(model.tsp.predict(bp, p, v, allc))
    cells = M.window(fix)
    fovea = model.pixels.mean(model.tsp.reconstruct(g, v, cells))
    full = full.scatter(1, cells[..., None].expand_as(fovea), fovea.to(full.dtype))
    x = ((full.float().clamp(-1, 1) + 1) * 127.5).round().byte()
    n = int(round((x.shape[-1] / 3) ** 0.5))
    return x.reshape(len(x), 9, 9, n, n, 3).transpose(2, 3).reshape(len(x), 9 * n, 9 * n, 3)


@torch.no_grad()
def warm(model, cfg, eps, ep_i, start, rng):
    """One game's real past 0..start-1 -> (cache, carry, predicted belief of frame start, record state, dims): the
    belief and record over the whole past, the denoiser's context over its last CONTEXT frames (training's chunks start
    with a context prefix of 8). Uniform looks."""
    recs = [[(ep_i, 1, t, *D.fixation_prior(rng, ())) for t in range(start)]]
    parts, pes = [], []
    for a in range(0, start, 512):                                     # the monitor's pieces (host memory)
        g = D.gather(eps, [recs[0][a:a + 512]])
        with TR.autocast(DEV, cfg):
            pes.append(model.perception(torch.as_tensor(g.pop('frames')).to(DEV), torch.as_tensor(g['fixation'], device=DEV)).parts())
        parts.append(g)
    c = TR.tensors({k: np.concatenate([g[k] for g in parts], 1) for k in parts[0]}, DEV)
    gen = torch.Generator(device=DEV).manual_seed(int(rng.integers(1 << 30)))
    with TR.autocast(DEV, cfg):
        obs = M.Percept(*(torch.cat(z, 1) for z in zip(*pes)), c['fixation'])
        st, carry, last, rins, preds = model.record.zero(1, DEV), model.belief.initial(1, DEV), None, [], []
        for a in range(0, start, 512):                                 # record and belief in pieces, their states carried
            sl = slice(a, min(a + 512, start))                           # (the record's states are ~330 KB per frame)
            o = M.Percept(*(x[:, sl] for x in obs.parts()), c['fixation'][:, sl])
            rin, states = model.record.scan(model.record.input(*o.parts()[:2], o.fix), c['first'][:, sl], st)
            y, carry = model.belief(model.belief.tokens(model.belief.percept_embed(o, states), c['reward'][:, sl],
                                                        c['terminated'][:, sl], c['action'][:, sl]), carry)
            first = y[:, :1] * 0 if last is None else last
            preds.append(torch.cat([first, y[:, 1::2][:, :-1]], 1)[:, -CONTEXT:])
            rins.append(rin[:, -CONTEXT:])
            st, last = states[:, -1], y[:, -1:]
        rin, belief = torch.cat(rins, 1)[:, -CONTEXT:], model.belief.memory(torch.cat(preds, 1)[:, -CONTEXT:])
        cache = model.denoiser.new_cache()
        for j, t in enumerate(range(start - CONTEXT, start)):
            cache = M.context_pass(model.denoiser, tuple(x[:, t:t + 1] for x in obs.parts()), c['prev_action'][:, t:t + 1],
                                   (belief[:, j:j + 1], rin[:, j:j + 1]), c['fixation'][:, t:t + 1], cache, cfg, gen)
    return cache, carry, last, st, [tuple(x.shape[2:]) for x in obs.parts()]


def stack(states):
    """Per-game warm states -> one batch."""
    caches, carries, bps, sts, dims = zip(*states)
    cache = {'t': caches[0]['t'], 'kv': [tuple(torch.cat([c['kv'][i][j] for c in caches]) for j in (0, 1))
                                          for i in range(len(caches[0]['kv']))]}
    carry = tuple(type(c0)(*(torch.cat([getattr(c[i], f) for c in carries]) for f in c0.__dataclass_fields__))
                  for i, c0 in enumerate(carries[0]))
    return cache, carry, torch.cat(bps), torch.cat(sts), dims[0]


@torch.no_grad()
def dream(model, cfg, eps, games, keys, seed, horizon, store):
    """games [(episode index, start frame)]; keys(t, frames [B, S, S, 3] host uint8, last [B]) -> the command after
    dreamed frame t [B]. Returns the stored arm."""
    rng = np.random.default_rng(seed)
    cache, carry, bp, st, dims = stack([warm(model, cfg, eps, e, s, rng) for e, s in games])
    cfg = dict(cfg, _dims=dims)
    B, den = len(games), model.denoiser
    gen = torch.Generator(device=DEV).manual_seed(seed)
    pa = torch.as_tensor([D.episode_fields(eps[e])['actions_taken'].numpy()[s - 1] for e, s in games], device=DEV)[:, None]
    first = torch.zeros(B, 1, dtype=torch.bool, device=DEV)
    log = {k: np.zeros((B, horizon), np.int64) for k in ('key', 'look_r', 'look_c', 'done')}
    log['reward'] = np.zeros((B, horizon), np.float32)
    last, t0 = np.zeros(B, np.int64), time.time()
    for t in range(horizon):
        look = torch.as_tensor(D.fixation_prior(rng, (B, 1)), device=DEV)
        with TR.autocast(DEV, cfg):
            cond = (model.belief.memory(bp), st[:, None])
            (z, fix) = M.sample(den, dims, pa, cond, look, cache, cfg, gen, choose=lambda p, v: look)
            cache = M.context_pass(den, z, pa, cond, fix, cache, cfg, gen)
            _, st_ = model.record.scan(model.record.input(z[0], z[1], fix), first, st)
            e_z = model.belief.percept_embed(M.Percept(*z, fix), st_)
            h = model.outcome.features(bp[:, 0], e_z[:, 0]).float()
            reward = model.outcome.sample_reward(h, gen)
            done = torch.rand(B, device=DEV, generator=gen) > model.outcome.cont_logit(h, reward).float().sigmoid()
            img = display(model, bp[:, 0], z[0][:, 0], z[1][:, 0], z[2][:, 0], fix[:, 0]).cpu().numpy()
        a = np.asarray(keys(t, img, last), np.int64)
        with TR.autocast(DEV, cfg):
            act = torch.as_tensor(a, device=DEV)[:, None]
            b_new, carry = model.belief(model.belief.tokens(e_z, reward[:, None], done[:, None], act), carry)
        bp, st, pa, last = b_new[:, 1:2], st_[:, 0], act, a
        store[:, t] = img
        log['key'][:, t], log['look_r'][:, t], log['look_c'][:, t] = a, look[:, 0, 0].cpu().numpy(), look[:, 0, 1].cpu().numpy()
        log['reward'][:, t], log['done'][:, t] = reward.cpu().numpy(), done.cpu().numpy()
        if t % 256 == 255:
            print(f'{t + 1} frames, {time.time() - t0:.0f} s', flush=True)
    if hasattr(store, 'flush'):
        store.flush()
    return dict(games=np.asarray(games, np.int64), seconds=np.asarray(time.time() - t0), **log)


@torch.no_grad()
def replay(model, cfg, eps, games, seed, horizon, store):
    """Teacher-forced: each game's real frames 0..start+horizon-1 through perception, record and belief; frames
    start.. decoded as the dream decodes (the predicted belief before the frame, the frame's own tokens)."""
    rng = np.random.default_rng(seed)
    keys, looks = [], []
    for e, s in games:
        L = s + horizon
        recs = [[(e, 1, t, *D.fixation_prior(rng, ())) for t in range(L)]]
        pes, parts = [], []
        for a in range(0, L, 512):
            g = D.gather(eps, [recs[0][a:a + 512]])
            with TR.autocast(DEV, cfg):
                pes.append(model.perception(torch.as_tensor(g.pop('frames')).to(DEV), torch.as_tensor(g['fixation'], device=DEV)).parts())
            parts.append(g)
        c = TR.tensors({k: np.concatenate([g[k] for g in parts], 1) for k in parts[0]}, DEV)
        out = []
        with TR.autocast(DEV, cfg):
            obs = M.Percept(*(torch.cat(z, 1) for z in zip(*pes)), c['fixation'])
            _, states = model.record.scan(model.record.input(*obs.parts()[:2], c['fixation']), c['first'], model.record.zero(1, DEV))
            embed = model.belief.percept_embed(obs, states)
            y, _ = model.belief(model.belief.tokens(embed, c['reward'], c['terminated'], c['action']), model.belief.initial(1, DEV))
            pred = torch.cat([y[:, :1] * 0, y[:, 1::2][:, :-1]], 1)
            for a in range(s, L, 256):
                sl = slice(a, min(a + 256, L))
                out.append(display(model, pred[0, sl], obs.p[0, sl], obs.g[0, sl], obs.v[0, sl], obs.fix[0, sl]).cpu().numpy())
        store[len(keys)] = np.concatenate(out)
        keys.append(c['action'][0, s:L].cpu().numpy())
        looks.append(c['fixation'][0, s:L].cpu().numpy())
        print('replayed', e, flush=True)
    looks = np.stack(looks)
    store.flush()
    return dict(games=np.asarray(games, np.int64), key=np.stack(keys), look_r=looks[..., 0], look_c=looks[..., 1])


def arm_games(eps, arm, horizon):
    fields = [D.episode_fields(e) for e in eps]
    if arm in ('open_start', 'replay'):
        return [(i, CONTEXT) for i, e in enumerate(eps) if e.T >= CONTEXT + horizon]
    if arm == 'walker_start':
        return [(i, CONTEXT) for i, f in enumerate(fields) if int(f['level'][0]) == 1]
    rng, out = np.random.default_rng(20261204), []
    for i, (e, f) in enumerate(zip(eps, fields)):
        if e.T < 600 + horizon:
            continue
        play = np.flatnonzero(f['game_state'].numpy()[:e.T - horizon + 1] == 0)
        play = play[play >= 600]
        if len(play):
            out.append((i, int(rng.choice(play))))
    return out


def fps(model, cfg, eps, frames=300):
    """Batch 1 (one player), the full loop with the display copied to the host, at K = 4 (trained), 2 and 1 sampler
    steps: seconds per frame over `frames` frames after the first 50."""
    games = arm_games(eps, 'open_start', HORIZON)[:1]
    acts = D.episode_fields(eps[games[0][0]])['actions_taken'].numpy()[CONTEXT:]
    out = {}
    for K in (4, 2, 1):
        c = dict(cfg, edm=dict(cfg['edm'], sampler=dict(cfg['edm']['sampler'], steps=K)))
        stamps = []
        def keys(t, img, last):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            return acts[t:t + 1]
        dream(model, c, eps, games, keys, 5, frames + 50, np.zeros((1, frames + 50, 288, 288, 3), np.uint8))
        dt = np.diff(stamps[50:])
        out[f'K{K}'] = {'median_ms': 1000 * float(np.median(dt)), 'p95_ms': 1000 * float(np.percentile(dt, 95)),
                        'fps': 1 / float(np.median(dt))}
        print(K, out[f'K{K}'], flush=True)
    out['gpu'] = torch.cuda.get_device_name()
    (OUT / 'fps.json').write_text(json.dumps(out, indent=1) + '\n')


def main(arm, horizon=HORIZON):
    model, cfg = load()
    eps = D.load_split(cfg)['dev']
    if arm == 'fps':
        return fps(model, cfg, eps)
    games = arm_games(eps, arm, horizon)
    print(arm, len(games), 'games', games, flush=True)
    seed = {'open_start': 1, 'walker_start': 2, 'open_mid': 3, 'replay': 4}[arm]
    OUT.mkdir(parents=True, exist_ok=True)
    store = np.lib.format.open_memmap(OUT / f'{arm}.npy', mode='w+', dtype=np.uint8, shape=(len(games), horizon, 288, 288, 3))
    if arm == 'replay':
        res = replay(model, cfg, eps, games, seed, horizon, store)
    else:
        if arm == 'walker_start':
            walker = J.Walker(len(games), seed)
            keys = lambda t, img, last: walker(img, last)
        else:
            acts = np.stack([D.episode_fields(eps[e])['actions_taken'].numpy()[s:s + horizon] for e, s in games])
            keys = lambda t, img, last: acts[:, t]
        res = dream(model, cfg, eps, games, keys, seed, horizon, store)
    np.savez(OUT / f'{arm}.npz', **res)
    meta = {'arm': arm, 'checkpoint': str(CKPT.relative_to(ROOT)), 'horizon': horizon, 'context': CONTEXT,
            'games': [[int(e), int(s), eps[e].key] for e, s in games], 'seconds': float(res.get('seconds', 0)),
            'sampler_steps': cfg['edm']['sampler']['steps']}
    (OUT / f'{arm}.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], *(int(x) for x in sys.argv[2:]))
