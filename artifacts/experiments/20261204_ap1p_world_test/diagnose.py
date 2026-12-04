"""Why the dream's Pac-Man leaves the keyed path (RESULTS.md: within ~0.5 s under identical keys), read at the token
level so the broken pixel heads stay out of it (the user, 12-04: run the counterfactual-key test, bundle what else tells
us more; their hypotheses: resolution, and data that carries little per transition).

  tokens    teacher-forced periphery tokens (bf16 on the GPU, as the dream's) and labels from the real frames: TRAIN
            games for fitting, every DEV game for checking and for the dreams' starting states
  fit       Pac-Man's position from the 81 periphery tokens (per cell, its 3 x 3 neighbourhood's tokens -> "his centre is
            in this cell" + offset; softmax over the cells and "absent"), and "ghosts frightened" (all tokens -> logit);
            checked on DEV real tokens
  rollouts  from DEV real states (the belief and record over the whole real past, the denoiser's context the last 16
            real frames, uniform looks):
            open      recorded keys, 64 frames, sampler K = 1, 4, 8 (drift's shape; whether sampling noise drives it)
            keys      each of the 5 keys held 16 frames, 2 samples each, K = 4 (the response to the key, its speed)
            deaths    from 40 frames before a real death, recorded keys, 200 frames; controls with no death in 200
            energizer from 6 frames before a real energizer, recorded keys, 60 frames; controls with none in 60
  report    readings, each beside its floor (the trackers on real tokens) or control

    python -m artifacts.experiments.20261204_ap1p_world_test.diagnose tokens|fit|rollouts|report
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, train as TR
from . import judge as J
from .dream import CONTEXT, DEV, HERE, load, stack

OUT = HERE / 'run' / 'diagnose'
REF = HERE / 'run' / 'reference.npz'
GRID = 9


# ---- labels from real frames (judge.py's detectors) ----

def labels(args):
    """One game's frames a..b -> Pac-Man's centre [n, 2] (NaN when absent) and 'ghosts frightened' [n]."""
    ep_key, a, b = args
    eps = _eps()
    off = ~np.load(REF)['wall'][24:272, J.PAD:J.PAD + 224]
    pos, scared = np.full((b - a + 1, 2), np.nan, np.float32), np.zeros(b - a + 1, bool)
    for c0 in range(a, b + 1, 256):
        fr = D.frames_of(eps[ep_key], c0, min(c0 + 255, b))
        for j, f in enumerate(fr):
            maze = f[24:272, J.PAD:J.PAD + 224]
            p = J.blobs(J.near(maze, J.COLOURS['pacman'], 70), 40, J.PAD, 24)
            if p:
                pos[c0 - a + j] = max(p, key=lambda x: x[2])[:2]
            scared[c0 - a + j] = bool(J.blobs(J.near(maze, J.COLOURS['scared'], 40) & off, 30))
    return pos, scared


_CFG = _EPS = None


def _eps():
    """Every TRAIN and DEV episode by key, loaded once per worker."""
    global _EPS
    if _EPS is None:
        S = D.load_split(_cfg())
        _EPS = {e.key: e for e in S['train'] + S['dev']}
    return _EPS


def _cfg():
    global _CFG
    if _CFG is None:
        import importlib
        _CFG = importlib.import_module('artifacts.experiments.20261203_ap1_pacman.train').recipe()
    return _CFG


# ---- teacher-forced passes ----

@torch.no_grad()
def game_pass(model, cfg, eps, e, rng, starts=(), scan=True):
    """One game's real frames 0..L-1 (L = T + 1, or max(starts) with starts) through perception (uniform looks) and,
    with scan, the record and belief in pieces split at every start. Returns periphery tokens [L, 81, 16] fp16 (host)
    and, per start, dream.warm's state (cache, carry, predicted belief, record state, dims)."""
    ep = eps[e]
    L = max(starts) if starts else ep.T + 1
    looks = D.fixation_prior(rng, (L,))
    bounds = sorted({0, L, *range(512, L, 512), *starts})
    need = {t for s in starts for t in range(s - CONTEXT, s)}
    st = carry = last = None
    if scan:
        st, carry = model.record.zero(1, DEV), model.belief.initial(1, DEV)
    toks, keep, snaps, dims = [], {}, {}, None
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = TR.tensors(D.gather(eps, [[(e, 1, t, *looks[t]) for t in range(a, b)]]), DEV)
        with TR.autocast(DEV, cfg):
            obs = model.perception(c['frames'], c['fixation'])
            dims = [tuple(x.shape[2:]) for x in obs.parts()]
            toks.append(obs.p[0].half().cpu())
            if scan:
                rin, states = model.record.scan(model.record.input(*obs.parts()[:2], c['fixation']), c['first'], st)
                y, carry = model.belief(model.belief.tokens(model.belief.percept_embed(obs, states), c['reward'],
                                                            c['terminated'], c['action']), carry)
                pred = torch.cat([y[:, :1] * 0 if last is None else last, y[:, 1::2][:, :-1]], 1)
                for j, t in enumerate(range(a, b)):
                    if t in need:
                        keep[t] = (tuple(x[:, j:j + 1].clone() for x in obs.parts()), rin[:, j:j + 1].clone(),   # copies: a
                                   pred[:, j:j + 1].clone(), c['prev_action'][:, j:j + 1].clone(),          # slice keeps its
                                   c['fixation'][:, j:j + 1].clone())                                       # whole chunk alive
                st, last = states[:, -1], y[:, -1:]
                if b in starts:
                    snaps[b] = (st, carry, last)
    warm = {}
    for s in starts:
        st_, carry_, last_ = snaps[s]
        cache = model.denoiser.new_cache()
        gen = torch.Generator(device=DEV).manual_seed(int(rng.integers(1 << 30)))
        with TR.autocast(DEV, cfg):
            for t in range(s - CONTEXT, s):
                parts, rin, pred, pa, fix = keep[t]
                cache = M.context_pass(model.denoiser, parts, pa, (model.belief.memory(pred), rin), fix, cache, cfg, gen)
        warm[s] = move((cache, carry_, last_, st_, dims), 'cpu')
    torch.cuda.empty_cache()
    return torch.cat(toks).numpy(), warm


def move(w, dev):
    """A warm state (cache, carry, predicted belief, record state, dims) to a device."""
    cache, carry, last, st, dims = w
    return ({'t': cache['t'], 'kv': [(k.to(dev), v.to(dev)) for k, v in cache['kv']]},
            tuple(type(c)(*(getattr(c, f).to(dev) for f in c.__dataclass_fields__)) for c in carry), last.to(dev), st.to(dev), dims)


def ready_cells(model, bp, p, v):
    """TSP's mean on the READY! strip's cells (row 5, columns 3-5) -> shown (judge.py's rule)."""
    cells = torch.tensor([5 * 9 + 3, 5 * 9 + 4, 5 * 9 + 5], device=DEV).expand(len(p), -1)
    x = model.pixels.mean(model.tsp.predict(bp, p, v, cells))
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().reshape(len(p), 3, 32, 32, 3).permute(0, 2, 1, 3, 4)
    strip = x.reshape(len(p), 32, 96, 3)[:, 0:8, 121 - 96:165 - 96].cpu().numpy()
    return J.near(strip, J.COLOURS['pacman'], 70).any(1).sum(-1) >= 30


@torch.no_grad()
def rollout(model, cfg, warms, keys, K, seed):
    """Warm states (one per stream) and keys [B, N] -> per step the periphery tokens [B, N, 81, 16] fp16 and READY!
    shown [B, N]: dream.py's loop without the full display."""
    cfg = dict(cfg, edm=dict(cfg['edm'], sampler=dict(cfg['edm']['sampler'], steps=K)))
    cache, carry, bp, st, dims = stack([move(w[:5], DEV) for w in warms])
    B, N = keys.shape
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rng = np.random.default_rng(seed)
    pa = torch.as_tensor([w[5] for w in warms], device=DEV)[:, None]
    first = torch.zeros(B, 1, dtype=torch.bool, device=DEV)
    toks, ready = np.zeros((B, N, 81, 16), np.float16), np.zeros((B, N), bool)
    den = model.denoiser
    for t in range(N):
        look = torch.as_tensor(D.fixation_prior(rng, (B, 1)), device=DEV)
        with TR.autocast(DEV, cfg):
            cond = (model.belief.memory(bp), st[:, None])
            z, fix = M.sample(den, dims, pa, cond, look, cache, cfg, gen, choose=lambda p, v: look)
            cache = M.context_pass(den, z, pa, cond, fix, cache, cfg, gen)
            _, st_ = model.record.scan(model.record.input(z[0], z[1], fix), first, st)
            e_z = model.belief.percept_embed(M.Percept(*z, fix), st_)
            h = model.outcome.features(bp[:, 0], e_z[:, 0]).float()
            reward = model.outcome.sample_reward(h, gen)
            done = torch.rand(B, device=DEV, generator=gen) > model.outcome.cont_logit(h, reward).float().sigmoid()
            ready[:, t] = ready_cells(model, bp[:, 0], z[0][:, 0], z[2][:, 0])
            act = torch.as_tensor(keys[:, t], device=DEV)[:, None]
            b_new, carry = model.belief(model.belief.tokens(e_z, reward[:, None], done[:, None], act), carry)
        toks[:, t] = z[0][:, 0].half().cpu().numpy()
        bp, st, pa = b_new[:, 1:2], st_[:, 0], act
    return toks, ready


# ---- the token readers ----

class Tracker(torch.nn.Module):
    """Pac-Man from periphery tokens [B, 81, 16]: per cell, its 3 x 3 neighbourhood's tokens and the cell's identity ->
    (logit: his centre is in this cell, offset in the cell / 32); one more logit: absent."""

    def __init__(self):
        super().__init__()
        self.cell = torch.nn.Embedding(81, 32)
        self.net = torch.nn.Sequential(torch.nn.Linear(144 + 32, 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
                                       torch.nn.GELU(), torch.nn.Linear(256, 3))
        self.absent = torch.nn.Sequential(torch.nn.Linear(81 * 16, 256), torch.nn.GELU(), torch.nn.Linear(256, 1))

    def forward(self, p):
        B = len(p)
        nb = F.unfold(p.transpose(1, 2).reshape(B, 16, GRID, GRID), 3, padding=1).transpose(1, 2)    # [B, 81, 144]
        h = self.net(torch.cat([nb, self.cell.weight.expand(B, -1, -1)], -1))
        return torch.cat([h[..., 0], self.absent(p.flatten(1))], 1), h[..., 1:].sigmoid()

    def read(self, p):
        """-> (x, y) in frame px [B, 2] (NaN when 'absent' wins), and the winning probability."""
        logit, off = self(p)
        pr = logit.softmax(1)
        k = pr.argmax(1)
        cell = k.clamp(max=80)
        xy = torch.stack([(cell % GRID).float(), (cell // GRID).float()], -1) * 32 + off[torch.arange(len(p)), cell] * 32
        xy[k == 81] = float('nan')
        return xy, pr.max(1).values


def target(pos):
    """Centres [B, 2] (NaN absent) -> (class: cell index or 81, offset in the cell / 32)."""
    ok = torch.isfinite(pos[:, 0])
    cx, cy = (pos[:, 0] // 32).clamp(0, 8), (pos[:, 1] // 32).clamp(0, 8)
    cls = torch.where(ok, (cy * GRID + cx).long(), torch.full_like(cx, 81).long())
    off = torch.stack([pos[:, 0] / 32 - cx, pos[:, 1] / 32 - cy], -1)
    return cls, torch.nan_to_num(off), ok


def fit_tracker(P, pos, steps=6000):
    torch.manual_seed(0)
    net = Tracker().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    P, pos = torch.as_tensor(P, device=DEV).float(), torch.as_tensor(pos, device=DEV)
    for s in range(steps):
        i = torch.randint(len(P), (512,), device=DEV)
        cls, off, ok = target(pos[i])
        logit, o = net(P[i])
        loss = F.cross_entropy(logit, cls) + 10 * (F.mse_loss(o[torch.arange(512, device=DEV), cls.clamp(max=80)], off, reduction='none').sum(-1) * ok).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    return net.eval()


def fit_scared(P, y, steps=3000):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(81 * 16, 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    P, y = torch.as_tensor(P, device=DEV).float().flatten(1), torch.as_tensor(y, device=DEV).float()
    for s in range(steps):
        i = torch.randint(len(P), (512,), device=DEV)
        loss = F.binary_cross_entropy_with_logits(net(P[i])[:, 0], y[i])
        opt.zero_grad(), loss.backward(), opt.step()
    return net.eval()


@torch.no_grad()
def apply(net, P, kind):
    out = []
    for a in range(0, len(P), 4096):
        x = torch.as_tensor(P[a:a + 4096], device=DEV).float()
        if kind == 'tracker':
            xy, pr = net.read(x)
            out.append(torch.cat([xy, pr[:, None]], 1).cpu().numpy())
        else:
            out.append(torch.sigmoid(net(x.flatten(1))[:, 0]).cpu().numpy())
    return np.concatenate(out)


# ---- stages ----

def tokens():
    """Teacher-forced tokens and labels: 25 TRAIN games (fitting), every DEV game (checking, starts)."""
    model, cfg = load()
    S = D.load_split(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    for split, games in (('train', S['train'][:25]), ('dev', S['dev'])):
        eps = S[split] if split == 'dev' else S['train']
        P = [game_pass(model, cfg, eps, i, rng, scan=False)[0] for i in range(len(games))]
        with ThreadPoolExecutor(6) as pool:                              # threads: a forked worker inherits data.py's
                                                                         # decode pool with its locks held (deadlock)
            lab = list(pool.map(labels, [(g.key, 0, g.T) for g in games]))
        np.savez(OUT / f'tokens_{split}.npz', P=np.concatenate(P), pos=np.concatenate([l[0] for l in lab]),
                 scared=np.concatenate([l[1] for l in lab]), offsets=np.r_[0, np.cumsum([len(p) for p in P])])
        print(split, 'tokens', sum(len(p) for p in P), flush=True)


def fit():
    tr, dv = (np.load(OUT / f'tokens_{s}.npz') for s in ('train', 'dev'))
    trk = fit_tracker(tr['P'], tr['pos'])
    sc = fit_scared(tr['P'], tr['scared'])
    torch.save({'tracker': trk.state_dict(), 'scared': sc.state_dict()}, OUT / 'readers.pt')
    r = apply(trk, dv['P'], 'tracker')
    has = np.isfinite(dv['pos'][:, 0])
    found = np.isfinite(r[:, 0])
    err = np.hypot(*(r[has & found, :2] - dv['pos'][has & found]).T)
    s = apply(sc, dv['P'], 'scared')
    out = {'pacman': {'present_found': float(found[has].mean()), 'absent_found': float(found[~has].mean()),
                      'median_px': float(np.median(err)), 'within_4px': float((err <= 4).mean()), 'within_8px': float((err <= 8).mean())},
           'scared': {'auc_proxy_accuracy': float(((s > 0.5) == dv['scared']).mean()), 'share_true': float(dv['scared'].mean()),
                      'recall': float((s[dv['scared']] > 0.5).mean()), 'false_rate': float((s[~dv['scared']] > 0.5).mean())}}
    (OUT / 'readers.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out), flush=True)


def starts_of(eps, rng):
    """DEV starting frames: open (play for the next 64 frames, no death, Pac-Man seen), deaths (40 frames before a
    death's onset), energizers (6 frames before), controls (play, no death in 200 and no energizer in 60)."""
    out = {'open': [], 'deaths': [], 'energizer': [], 'control': []}
    for i, ep in enumerate(eps):
        f = D.episode_fields(ep)
        st, r = f['game_state'].numpy(), np.r_[0, f['rewards'].numpy()]
        onset = np.flatnonzero((st[1:] == 2) & (st[:-1] == 0)) + 1
        energ = np.flatnonzero((r % 100 == 50) & (st == 0))
        ok = lambda s, n: s >= 600 and s + n <= ep.T and (st[s:s + n] == 0).all()
        cand = [s for s in range(600, ep.T - 64, 97) if ok(s, 64)]
        out['open'] += [(i, int(s)) for s in rng.permutation(cand)[:3]]
        out['deaths'] += [(i, int(s - 40)) for s in onset if s - 40 >= 600 and s + 160 <= ep.T and (st[s - 40:s] == 0).all()]
        out['energizer'] += [(i, int(s - 6)) for s in energ if s - 6 >= 600 and s + 54 <= ep.T and (st[s - 6:s] == 0).all()]
        ctl = [s for s in range(600, ep.T - 200, 131) if (st[s:s + 200] == 0).all() and not np.isin(np.arange(s, s + 60), energ).any()]
        out['control'] += [(i, int(s)) for s in rng.permutation(ctl)[:2]]
    for k in ('deaths', 'energizer'):
        out[k] = [out[k][j] for j in rng.permutation(len(out[k]))[:80]]
    return out


def rollouts():
    model, cfg = load()
    eps = D.load_split(cfg)['dev']
    rng = np.random.default_rng(1204)
    S = starts_of(eps, rng)
    acts = [D.episode_fields(e)['actions_taken'].numpy() for e in eps]
    print({k: len(v) for k, v in S.items()}, flush=True)
    per_game = {}
    for kind, v in S.items():
        for e, s in v:
            per_game.setdefault(e, set()).add(s)
    warm = {}
    for e, ss in sorted(per_game.items()):
        _, w = game_pass(model, cfg, eps, e, rng, sorted(ss))
        for s, x in w.items():
            warm[e, s] = (*x, int(acts[e][s - 1]))
    print('warm states', len(warm), flush=True)
    res = {}
    def run(name, starts, keys, K, seed, chunk=200):
        T, R = [], []
        for a in range(0, len(starts), chunk):
            t_, r_ = rollout(model, cfg, [warm[x] for x in starts[a:a + chunk]], keys[a:a + chunk], K, seed + a)
            T.append(t_), R.append(r_)
        res[name] = (np.concatenate(T), np.concatenate(R))
        print(name, flush=True)
    rec = lambda starts, n: np.stack([acts[e][s:s + n] for e, s in starts])
    for K in (1, 4, 8):
        run(f'open_K{K}', S['open'], rec(S['open'], 64), K, 10 + K)
    ks = [x for x in S['open'][:60] for _ in range(10)]
    held = np.repeat(np.tile(np.repeat(np.arange(5), 2), 60)[:, None], 16, 1)
    run('keys', ks, held, 4, 100)
    run('deaths', S['deaths'], rec(S['deaths'], 200), 4, 200)
    run('control', S['control'], rec(S['control'], 200), 4, 300)
    run('energizer', S['energizer'], rec(S['energizer'], 60), 4, 400)
    np.savez(OUT / 'rollouts.npz', **{f'{k}_tokens': v[0] for k, v in res.items()}, **{f'{k}_ready': v[1] for k, v in res.items()},
             **{f'starts_{k}': np.array(v) for k, v in S.items()}, keys_held=held)


def report():
    """Readings from rollouts.npz with the readers fitted on TRAIN (each beside the readers on DEV real tokens)."""
    R, dv = np.load(OUT / 'rollouts.npz'), np.load(OUT / 'tokens_dev.npz')
    sd = torch.load(OUT / 'readers.pt')
    trk, sc = Tracker().to(DEV), torch.nn.Sequential(torch.nn.Linear(81 * 16, 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).to(DEV)
    trk.load_state_dict(sd['tracker']), sc.load_state_dict(sd['scared'])
    trk.eval(), sc.eval()
    off = dv['offsets']
    eps = D.load_split(_cfg())['dev']
    real_pos = lambda e, t: dv['pos'][off[e] + t]
    real_tok = lambda e, t: dv['P'][off[e] + t]
    out = {'readers_on_real': json.loads((OUT / 'readers.json').read_text())}
    track = lambda tok: apply(trk, tok.reshape(-1, 81, 16), 'tracker').reshape(*tok.shape[:2], 3)
    # 1. open loop: error against the real Pac-Man by horizon, displacement, one-step token signal / error
    starts = R['starts_open']
    rp = np.stack([[real_pos(e, s + t) for t in range(64)] for e, s in starts])                     # [B, 64, 2]
    rp0 = np.stack([real_pos(e, s - 1) for e, s in starts])
    for K in (1, 4, 8):
        tr = track(R[f'open_K{K}_tokens'])
        err = np.hypot(*(tr[..., :2] - rp).transpose(2, 0, 1))
        row = {}
        for n in (1, 2, 4, 8, 16, 32, 64):
            v = err[:, n - 1][np.isfinite(err[:, n - 1])]
            row[f'n{n}'] = {'median_px': round(float(np.median(v)), 1), 'within_8px': round(float((v <= 8).mean()), 3),
                            'found': round(float(np.isfinite(tr[:, n - 1, 0]).mean()), 3)}
        for n in (8, 16, 32):
            dd, dr = tr[:, n - 1, :2] - rp0, rp[:, n - 1] - rp0
            ok = np.isfinite(dd).all(1) & np.isfinite(dr).all(1) & (np.hypot(*dr.T) > 4)
            cos = (dd[ok] * dr[ok]).sum(1) / (np.hypot(*dd[ok].T) * np.hypot(*dr[ok].T) + 1e-9)
            row[f'displacement_n{n}'] = {'dream_over_real_median': round(float(np.median(np.hypot(*dd[ok].T) / np.hypot(*dr[ok].T))), 2),
                                         'direction_cosine_median': round(float(np.median(cos)), 2), 'n': int(ok.sum())}
        out[f'open_K{K}'] = row
    tok4 = R['open_K4_tokens'].astype(np.float32)
    sig, noise, rel = [], [], []
    for b, (e, s) in enumerate(starts):
        p = real_pos(e, s)
        if not np.isfinite(p).all():
            continue
        c = int(p[1] // 32) * 9 + int(p[0] // 32)
        t1, t0 = real_tok(e, s).astype(np.float32), real_tok(e, s - 1).astype(np.float32)
        sig.append(np.linalg.norm(t1[c] - t0[c])), noise.append(np.linalg.norm(tok4[b, 0, c] - t1[c]))
        rel.append(np.linalg.norm(tok4[b, 0, c] - t0[c]))
    out['one_step_token_in_pacman_cell'] = {'real_change_median': round(float(np.median(sig)), 3),
                                            'dream_error_median': round(float(np.median(noise)), 3),
                                            'dream_change_median': round(float(np.median(rel)), 3), 'n': len(sig)}
    # 2. held keys: endpoint after 16 frames against the maze rule (Player.steer: a held key turns him at once when the
    #    next tile that way is floor; otherwise he keeps his direction)
    kstarts = np.repeat(R['starts_open'][:60], 10, 0)
    end = track(R['keys_tokens'])[:, 15, :2]
    comply, eff_between, eff_within, speed, moved = [], [], [], [], []
    for j in range(60):
        e, s = kstarts[j * 10]
        p0, pm = real_pos(e, s - 1), real_pos(e, s - 3)
        if not (np.isfinite(p0).all() and np.isfinite(pm).all()):
            continue
        cur = p0 - pm
        cdir = None if np.abs(cur).max() < 1.5 else ((1 if cur[1] < 0 else 3) if abs(cur[1]) > abs(cur[0]) else (2 if cur[0] < 0 else 4))
        col, row_ = J.tile_of(*p0)
        ends = end[j * 10:(j + 1) * 10]
        for k in range(5):
            exp = k if k and J.floor(col + J.DIRS[k][0], row_ + J.DIRS[k][1]) else cdir
            for q in ends[2 * k:2 * k + 2]:
                if not np.isfinite(q).all():
                    continue
                d = q - p0
                got = None if np.abs(d).max() < 8 else ((1 if d[1] < 0 else 3) if abs(d[1]) > abs(d[0]) else (2 if d[0] < 0 else 4))
                if exp is not None:
                    comply.append(got == exp)
                moved.append(got is not None)
                speed.append(np.hypot(*d) / 16)
        means = [np.nanmean(ends[2 * k:2 * k + 2], 0) for k in range(5)]
        eff_between.append(np.nanmean([np.hypot(*(a - b)) for i, a in enumerate(means) for b in means[i + 1:]]))
        eff_within.append(np.nanmean([np.hypot(*(ends[2 * k] - ends[2 * k + 1])) for k in range(5)]))
    out['held_keys'] = {'moves_where_the_rule_says': round(float(np.mean(comply)), 3), 'n': len(comply),
                        'moved_8px_in_16_frames': round(float(np.mean(moved)), 3),
                        'speed_px_per_frame_median': round(float(np.nanmedian(speed)), 2), 'real_speed_px_per_frame': 2.5,
                        'endpoint_spread_between_keys_px': round(float(np.nanmedian(eff_between)), 1),
                        'endpoint_spread_same_key_px': round(float(np.nanmedian(eff_within)), 1)}
    # 3. deaths and energizers against controls
    def onset(x):
        return int(np.argmax(x)) if x.any() else None
    d_ready, c_ready = R['deaths_ready'], R['control_ready']
    dreal = []
    for e, s in R['starts_deaths']:
        st = D.episode_fields(eps[e])['game_state'].numpy()[s:s + 200]
        dreal.append(onset(st == 1))
    out['deaths'] = {'dream_ready_within_200': round(float(d_ready.any(1).mean()), 3), 'control_ready_within_200': round(float(c_ready.any(1).mean()), 3),
                     'dream_ready_onset_median': float(np.median([onset(x) for x in d_ready if x.any()])) if d_ready.any() else None,
                     'real_ready_onset_median': float(np.median([x for x in dreal if x is not None])),
                     'n': len(d_ready), 'controls': len(c_ready)}
    pr = lambda tok: apply(sc, tok.reshape(-1, 81, 16), 'scared').reshape(tok.shape[:2])
    es, cs = pr(R['energizer_tokens']), pr(R['control_tokens'][:, :60])
    real_sc = lambda starts: np.stack([dv['scared'][off[e] + s + 6:off[e] + s + 40] for e, s in starts]).any(1).mean()
    out['energizer'] = {'dream_frightened_within_frames_6_40': round(float((es[:, 6:40] > 0.5).any(1).mean()), 3),
                        'control_frightened_within_frames_6_40': round(float((cs[:, 6:40] > 0.5).any(1).mean()), 3),
                        'real_energizer_frightened_6_40': round(float(real_sc(R['starts_energizer'])), 3),
                        'real_control_frightened_6_40': round(float(real_sc(R['starts_control'])), 3),
                        'n': len(es), 'controls': len(cs)}
    (OUT / 'report.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    {'tokens': tokens, 'fit': fit, 'rollouts': rollouts, 'report': report}[sys.argv[1]]()
