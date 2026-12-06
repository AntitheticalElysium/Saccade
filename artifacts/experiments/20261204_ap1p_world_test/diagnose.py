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
  report    readings, each beside its floor (the trackers on real tokens), the game rule (from the same starts with the
            recorded keys and with none: what the keys add over dead reckoning) or control

    python -m artifacts.experiments.20261204_ap1p_world_test.diagnose tokens|fit|rollouts|report

Another world: WORLD=<its experiment> (dream.py), e.g. 20261204_ap1_pacman_v2 (corpus v2, 6 game updates per frame
against v1's 2), its readings in its own run/diagnose. Every horizon above is AP1-P's in frames, taken at equal game time
(f below: 40 frames at k = 2 are 13 at k = 6); the rollouts' own lengths (open 64, held keys 16) stay in frames, and the
held keys are read at 30 game updates (v1 frame 15, v2 frame 5) and at frame 16.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, train as TR
from . import judge as J
from . import dream as W
from .dream import CONTEXT, DEV, HERE, load, stack

TAG = sys.argv[2] if len(sys.argv) > 2 else 'ckpt_10'                  # the checkpoint read (ckpt_10: the run's end)
OUT = W.OUT / ('diagnose' if TAG == 'ckpt_10' else f'diagnose_{TAG}')
W.CKPT = W.CKPT.parent / f'{TAG}.pt'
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
        _CFG = importlib.import_module(f'artifacts.experiments.{W.WORLD}.train').recipe()
    return _CFG


KU = json.loads((W.ROOT / _cfg()['data']['corpus'] / 'manifest.json').read_text())['k_updates_per_frame']   # game updates
f = lambda n: max(1, round(n * 2 / KU))                 # per frame; AP1-P's n frames (k = 2) here, at equal game time
gap = lambda a, b: np.hypot((a[..., 0] - b[..., 0] + 112) % 224 - 112, a[..., 1] - b[..., 1])   # px; the tunnel wraps
                                                                                              # x (the maze: 224 px)


# ---- teacher-forced passes ----

@torch.no_grad()
def game_pass(model, cfg, eps, e, rng, starts=(), scan=True, older_only=False, latest_context=False,
              fixed_context=False, persistent_context=False):
    """One game's real frames 0..L-1 (L = T + 1, or max(starts) with starts) through perception (uniform looks) and,
    with scan, the record and belief in pieces split at every start. Returns periphery tokens [L, 81, 16] fp16 (host)
    and, per start, dream.warm's state (cache, carry, predicted belief, record state, dims)."""
    ep = eps[e]
    L = max(starts) if starts else ep.T + 1
    looks = D.fixation_prior(rng, (L,))
    bounds = sorted({0, L, *range(512, L, 512), *starts})
    delayed=model.denoiser.window if older_only else 0
    need = {t for s in starts for t in range(s - CONTEXT - delayed, s)}
    st = carry = last = None
    if scan:
        st, carry = model.record.zero(1, DEV), model.belief.initial(1, DEV)
    toks, keep, snaps, dims = [], {}, {}, None
    context_keep,noisy_snaps={},{}
    context_gen=None
    if fixed_context or persistent_context:
        from saccade.persistent_context import make_context

        context_gen=torch.Generator(device=DEV).manual_seed(int(rng.integers(1<<30)))
        noisy_state=model.record.zero(1,DEV)
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = TR.tensors(D.gather(eps, [[(e, 1, t, *looks[t]) for t in range(a, b)]]), DEV)
        with TR.autocast(DEV, cfg):
            obs = model.perception(c['frames'], c['fixation'])
            if context_gen is not None:
                context=make_context(obs.parts(),cfg["edm"]["shortcut"],context_gen)
                context_keep.update({t:tuple(x[:,t-a:t-a+1].clone() for x in context)
                                     for t in range(a,b) if t in need})
            dims = [tuple(x.shape[2:]) for x in obs.parts()]
            toks.append(obs.p[0].half().cpu())
            if scan:
                rin, states = model.record.scan(model.record.input(*obs.parts()[:2], c['fixation']), c['first'], st)
                y, carry = model.belief(model.belief.tokens(model.belief.percept_embed(obs, states), c['reward'],
                                                            c['terminated'], c['action']), carry)
                if persistent_context:
                    rin,noisy_after=model.record.scan(model.record.input(*context[:2],c["fixation"]),c["first"],noisy_state)
                    noisy_state=noisy_after[:,-1]
                    if b in starts:
                        noisy_snaps[b]=noisy_state.cpu()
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
        difference=torch.zeros_like(st_)
        with TR.autocast(DEV, cfg):
            for t in range(s - CONTEXT, s):
                parts, rin, pred, pa, fix = keep[t]
                if older_only:
                    from saccade.record_history import age_record

                    rin=age_record(model.record,keep[t-delayed][1],delayed)
                captured=[] if latest_context else None
                if latest_context:
                    rin=rin+difference[:,None]
                cache = M.context_pass(model.denoiser, parts, pa, (model.belief.memory(pred), rin), fix, cache, cfg, gen,
                                       noisy_coarse=captured,prepared=context_keep.get(t))
                if latest_context:
                    from saccade.record_feedback import write_difference

                    difference=write_difference(model.record,(captured[0]-parts[0])[:,0])
        warm[s] = move((cache, carry_, last_, st_, dims), 'cpu')
        if older_only:
            warm[s]=warm[s],tuple(keep[t][1][:,0].cpu() for t in range(s-delayed,s))
        if latest_context:
            warm[s]=warm[s],difference.cpu()
        if persistent_context:
            warm[s]=warm[s],noisy_snaps[s]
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
def rollout(model, cfg, warms, keys, K, seed, groups=None):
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
        look = D.fixation_prior(rng, (B, 1)) if groups is None else D.fixation_prior(rng, (groups.max() + 1, 1))[groups]
        look = torch.as_tensor(look, device=DEV)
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
    """Teacher-forced tokens and labels: TRAIN games up to AP1-P's 25 games' 73,707 frames (fitting; corpus v2's games
    are 3.5x shorter), every DEV game (checking, starts)."""
    model, cfg = load()
    S = D.load_split(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    n = int(np.searchsorted(np.cumsum([g.T + 1 for g in S['train']]), 73707)) + 1
    for split, games in (('train', S['train'][:n]), ('dev', S['dev'])):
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
    err = gap(r[has & found, :2], dv['pos'][has & found])
    s = apply(sc, dv['P'], 'scared')
    out = {'pacman': {'present_found': float(found[has].mean()), 'absent_found': float(found[~has].mean()),
                      'median_px': float(np.median(err)), 'within_4px': float((err <= 4).mean()), 'within_8px': float((err <= 8).mean())},
           'scared': {'auc_proxy_accuracy': float(((s > 0.5) == dv['scared']).mean()), 'share_true': float(dv['scared'].mean()),
                      'recall': float((s[dv['scared']] > 0.5).mean()), 'false_rate': float((s[~dv['scared']] > 0.5).mean())}}
    (OUT / 'readers.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out), flush=True)


def starts_of(eps, rng):
    """DEV starting frames, at least 600 frames in: open (play for the next 64 frames, no death, Pac-Man seen), deaths
    (40 frames before a death's onset), energizers (6 frames before), controls (play, no death in 200 and no energizer in
    60). Horizons in AP1-P's frames (f); at most 152 open starts (AP1-P's count), a random subset in game order."""
    out = {'open': [], 'deaths': [], 'energizer': [], 'control': []}
    for i, ep in enumerate(eps):
        fl = D.episode_fields(ep)
        st, r = fl['game_state'].numpy(), np.r_[0, fl['rewards'].numpy()]
        onset = np.flatnonzero((st[1:] == 2) & (st[:-1] == 0)) + 1
        energ = np.flatnonzero((r % 100 == 50) & (st == 0))
        ok = lambda s, n: s >= f(600) and s + n <= ep.T and (st[s:s + n] == 0).all()
        cand = [s for s in range(f(600), ep.T - 64, f(97)) if ok(s, 64)]
        out['open'] += [(i, int(s)) for s in rng.permutation(cand)[:3]]
        out['deaths'] += [(i, int(s - f(40))) for s in onset
                          if s - f(40) >= f(600) and s + f(160) <= ep.T and (st[s - f(40):s] == 0).all()]
        out['energizer'] += [(i, int(s - f(6))) for s in energ
                             if s - f(6) >= f(600) and s + f(54) <= ep.T and (st[s - f(6):s] == 0).all()]
        ctl = [s for s in range(f(600), ep.T - f(200), f(131))
               if (st[s:s + f(200)] == 0).all() and not np.isin(np.arange(s, s + f(60)), energ).any()]
        out['control'] += [(i, int(s)) for s in rng.permutation(ctl)[:2]]
    if len(out['open']) > 152:
        out['open'] = [out['open'][j] for j in np.sort(rng.permutation(len(out['open']))[:152])]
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
    run('deaths', S['deaths'], rec(S['deaths'], f(200)), 4, 200)
    run('control', S['control'], rec(S['control'], f(200)), 4, 300)
    run('energizer', S['energizer'], rec(S['energizer'], f(60)), 4, 400)
    np.savez(OUT / 'rollouts.npz', **{f'{k}_tokens': v[0] for k, v in res.items()}, **{f'{k}_ready': v[1] for k, v in res.items()},
             **{f'starts_{k}': np.array(v) for k, v in S.items()}, keys_held=held)


def dir_of(d, thr=1.0):
    if not np.isfinite(d).all() or np.abs(d).max() < thr:
        return None
    return (1 if d[1] < 0 else 3) if abs(d[1]) > abs(d[0]) else (2 if d[0] < 0 else 4)


def simulate(p0, cur, keys, v):
    """The game's rule (the remake's Player.steer / step) in frame px at a continuous speed v px per frame, 2 sub-steps
    per game update, one key per frame -> his position at each frame's end [n, 2]: a held key turns him at once when the
    next tile that way is floor; otherwise he keeps his direction and stops at mid-tile facing a wall; released, a
    stopped Pac-Man takes the remembered direction. Matches real constant-key stretches of 16 frames to a median 6.5 px
    on AP1-P's corpus (held_keys_engine_rule.json; rule_on_real)."""
    x, y = float(p0[0]) - J.PAD, float(p0[1])
    d, nxt, stopped = cur, cur, cur is None
    out = []
    for i in range(len(keys) * 2 * KU):
        key = int(keys[i // (2 * KU)])
        tx, ty = int(x // 8), int(y // 8)
        if key in J.DIRS and J.floor(tx + J.DIRS[key][0], ty + J.DIRS[key][1]):
            d, stopped = key, False
        elif key in J.DIRS and not stopped:
            nxt = key
        if d is not None:
            dx, dy = J.DIRS[d]
            mx, my = tx * 8 + 3.5, ty * 8 + 3.5
            if (x - mx) * dx + (y - my) * dy >= 0 and not J.floor(tx + dx, ty + dy):
                stopped = True
                if key == 0 and nxt != d and nxt in J.DIRS and J.floor(tx + J.DIRS[nxt][0], ty + J.DIRS[nxt][1]):
                    d, stopped = nxt, False
            else:
                s = v / (2 * KU)
                x, y = x + dx * s, y + dy * s
                if dx:
                    y += np.clip(my - y, -s, s)
                else:
                    x += np.clip(mx - x, -s, s)
                x %= 224
        if (i + 1) % (2 * KU) == 0:
            out.append((x + J.PAD, y))
    return np.array(out)


def motion(pos, e, s):
    """Pac-Man's last position before frame s, his speed (px per frame) and direction over the last f(2) frames (AP1-P:
    2 frames, 4 game updates; v2: 1 frame, 6), or None if he wasn't seen."""
    p0, pm = pos(e, s - 1), pos(e, s - 1 - f(2))
    if not (np.isfinite(p0).all() and np.isfinite(pm).all()):
        return None
    return p0, np.hypot(*(p0 - pm)) / f(2), dir_of(p0 - pm, KU * f(2) / 4)


def held_readings(end, starts, pos, n=16):
    """Held-key endpoints at frame n [60 * 10, 2] (5 keys x 2 samples per start) -> distance from the game rule's
    endpoint, and the endpoint variance split into the key's part and the sampling part (unbiased, 2 samples per key).
    Where a key moves the rule's endpoint more than 16 px from no key's: is the dream nearer the keyed endpoint than the
    no-key one, against the same start's no-key samples judged alike (the control)."""
    de, vk, vn, vg, pair = [], [], [], [], []
    near, hit, ctl, lost = [], [], [], 0
    for j in range(len(end) // 10):
        e, s = starts[j * 10]
        if (m := motion(pos, e, s)) is None:
            continue
        p0, v, cur = m
        v = np.clip(v, 0.75 * KU, 1.75 * KU)
        E = end[j * 10:(j + 1) * 10].reshape(5, 2, 2)
        sims = np.stack([simulate(p0, cur, np.full(n, k), v)[-1] for k in range(5)])
        de += [gap(q, sims[k]) for k in range(5) for q in E[k] if np.isfinite(q).all()]
        for k in range(1, 5):
            if gap(sims[k], sims[0]) > 16:
                lost += int((~np.isfinite(E[k]).all(1)).sum())
                near += [gap(q, sims[k]) < gap(q, sims[0]) for q in E[k] if np.isfinite(q).all()]
                hit += [gap(q, sims[k]) <= 8 for q in E[k] if np.isfinite(q).all()]
                ctl += [gap(q, sims[k]) < gap(q, sims[0]) for q in E[0] if np.isfinite(q).all()]
        pair += [gap(E[k, 0], E[k, 1]) for k in range(5) if np.isfinite(E[k]).all()]
        if np.isfinite(E).all():
            w = ((E[:, 0] - E[:, 1]) ** 2).sum(-1).mean() / 2
            m = E.mean(1)
            vk.append(max(((m - m.mean(0)) ** 2).sum(-1).mean() * 5 / 4 - w / 2, 0)), vn.append(w)
            vg.append(((sims - sims.mean(0)) ** 2).sum(-1).mean() * 5 / 4)
    de, k, n = np.array(de), float(np.mean(vk)), float(np.mean(vn))
    return {'from_game_rule_median_px': round(float(np.median(de)), 1), 'within_8px': round(float((de <= 8).mean()), 3),
            'same_key_pair_distance_median_px': round(float(np.median(pair)), 1),
            'key_share': round(k / (k + n), 3), 'key_rms_px': round(k ** 0.5, 1), 'sampling_rms_px': round(n ** 0.5, 1),
            'game_rule_key_rms_px': round(float(np.mean(vg)) ** 0.5, 1), 'starts': len(vk), 'endpoints': len(de),
            'where_the_key_moves_the_rule': {'nearer_keyed_endpoint': round(float(np.mean(near)), 3),
                                             'control_no_key_samples': round(float(np.mean(ctl)), 3),
                                             'within_8px_of_keyed_endpoint': round(float(np.mean(hit)), 3),
                                             'samples': len(near) + lost, 'lost': lost, 'control_samples': len(ctl)}}


def rule_on_real(eps, pos, n):
    """The game rule's own floor: real DEV stretches of n frames under one key (in play, Pac-Man seen at both ends,
    moving 0.5-2 px per game update), its endpoint against the real one (held_keys_engine_rule.json's check)."""
    err = []
    for e, ep in enumerate(eps):
        fl = D.episode_fields(ep)
        st, a = fl['game_state'].numpy(), fl['actions_taken'].numpy()
        for s in range(f(600), ep.T - n - 4, f(37)):
            if not ((st[s - 1 - f(2):s + n + 1] == 0).all() and (a[s:s + n] == a[s]).all()):
                continue
            if (m := motion(pos, e, s)) is None or not np.isfinite(pn := pos(e, s + n - 1)).all():
                continue
            p0, v, cur = m
            if KU / 2 <= v <= 2 * KU:
                err.append(gap(simulate(p0, cur, a[s:s + n], v)[-1], pn))
    err = np.array(err)
    return {'n': len(err), 'median_px': round(float(np.median(err)), 1), 'within_8px': round(float((err <= 8).mean()), 3)}


def checks():
    """ckpt_10: the held keys again with one look sequence shared by a start's 10 streams (the look's own randomness
    out). Other tags: open loop (K = 4) and held keys from the same starts (readers fitted on that checkpoint's tokens)."""
    model, cfg = load()
    eps = D.load_split(cfg)['dev']
    main = np.load(HERE / 'run' / 'diagnose' / 'rollouts.npz')
    rng = np.random.default_rng(1204)
    acts = [D.episode_fields(e)['actions_taken'].numpy() for e in eps]
    opens = [tuple(x) for x in main['starts_open']]
    warm = {}
    for e in sorted({e for e, _ in opens}):
        _, w = game_pass(model, cfg, eps, e, rng, sorted(s for g, s in opens if g == e))
        warm.update({(e, s): (*x, int(acts[e][s - 1])) for s, x in w.items()})
    ks = [opens[j] for j in range(60) for _ in range(10)]
    held = main['keys_held']
    out = {}
    if TAG == 'ckpt_10':
        T = [rollout(model, cfg, [warm[x] for x in ks[a:a + 200]], held[a:a + 200], 4, 500 + a, np.arange(200) // 10)[0]
             for a in range(0, 600, 200)]
        out['keys_shared_looks_tokens'] = np.concatenate(T)
    else:
        out['open_K4_tokens'] = rollout(model, cfg, [warm[x] for x in opens], np.stack([acts[e][s:s + 64] for e, s in opens]), 4, 14)[0]
        out['keys_tokens'] = np.concatenate([rollout(model, cfg, [warm[x] for x in ks[a:a + 200]], held[a:a + 200], 4, 100 + a)[0]
                                             for a in range(0, 600, 200)])
    np.savez(OUT / 'checks.npz', **out)
    print('checks', TAG, list(out), flush=True)


def compare():
    """The checks' readings beside the main bundle's (CPU)."""
    main, dv = np.load(HERE / 'run' / 'diagnose' / 'rollouts.npz'), np.load(HERE / 'run' / 'diagnose' / 'tokens_dev.npz')
    off = dv['offsets']
    pos = lambda e, t: dv['pos'][off[e] + t]
    starts = np.repeat(main['starts_open'][:60], 10, 0)
    def reader(tag):
        d = HERE / 'run' / ('diagnose' if tag == 'ckpt_10' else f'diagnose_{tag}')
        t = Tracker().to(DEV)
        t.load_state_dict(torch.load(d / 'readers.pt', map_location=DEV)['tracker'])
        return t.eval(), json.loads((d / 'readers.json').read_text())['pacman']
    out = {}
    t10, r10 = reader('ckpt_10')
    end = lambda t, tok: apply(t, tok[:, 15].astype(np.float32), 'tracker')[:, :2]
    out['ckpt_10_independent_looks'] = held_readings(end(t10, main['keys_tokens']), starts, pos)
    c10 = HERE / 'run' / 'diagnose' / 'checks.npz'
    if c10.exists():
        out['ckpt_10_shared_looks'] = held_readings(end(t10, np.load(c10)['keys_shared_looks_tokens']), starts, pos)
    c05 = HERE / 'run' / 'diagnose_ckpt_05' / 'checks.npz'
    if c05.exists():
        t05, r05 = reader('ckpt_05')
        C = np.load(c05)
        out['ckpt_05_readers_on_real'] = r05
        out['ckpt_05_held_keys'] = held_readings(end(t05, C['keys_tokens']), starts, pos)
        so = main['starts_open']
        rp = np.stack([[pos(e, s + t) for t in range(64)] for e, s in so])
        for tag, t, tok in (('ckpt_05', t05, C['open_K4_tokens']), ('ckpt_10', t10, main['open_K4_tokens'])):
            tr = apply(t, tok.reshape(-1, 81, 16).astype(np.float32), 'tracker').reshape(*tok.shape[:2], 3)
            err = np.hypot(*(tr[..., :2] - rp).transpose(2, 0, 1))
            out[f'{tag}_open_K4_median_px'] = {f'n{n}': round(float(np.nanmedian(err[:, n - 1])), 1) for n in (1, 4, 8, 16, 32, 64)}
    (OUT / 'compare.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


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
    out = {'world': W.WORLD, 'game_updates_per_frame': KU, 'readers_on_real': json.loads((OUT / 'readers.json').read_text())}
    track = lambda tok: apply(trk, tok.reshape(-1, 81, 16), 'tracker').reshape(*tok.shape[:2], 3)
    # 1. open loop: error against the real Pac-Man by horizon (by frame, a lost Pac-Man a miss), beside the game rule
    #    from the same starts with the recorded keys and with none (what the keys add over dead reckoning);
    #    displacement; one-step token signal / error
    starts = R['starts_open']
    rp = np.stack([[real_pos(e, s + t) for t in range(64)] for e, s in starts])                     # [B, 64, 2]
    rp0 = np.stack([real_pos(e, s - 1) for e, s in starts])
    present = np.isfinite(rp[..., 0])
    within8 = lambda err, ok: [round(float((err[:, n][ok[:, n]] <= 8).mean()), 3) for n in range(64)]
    acts = [D.episode_fields(x)['actions_taken'].numpy() for x in eps]
    rule = {'recorded_keys': np.full((len(starts), 64, 2), np.nan), 'no_key': np.full((len(starts), 64, 2), np.nan)}
    for b, (e, s) in enumerate(starts):
        if (m := motion(real_pos, e, s)) is not None:
            p0, v, cur = m
            v = np.clip(v, 0.75 * KU, 1.75 * KU)
            rule['recorded_keys'][b], rule['no_key'][b] = simulate(p0, cur, acts[e][s:s + 64], v), simulate(p0, cur, np.zeros(64), v)
    out['open_game_rule'] = {}
    for k, x in rule.items():                                            # starts where the rule has his motion
        err, ok = gap(x, rp), present & np.isfinite(x[..., 0])
        out['open_game_rule'][k] = {'median_px_by_frame': [round(float(np.median(err[:, n][ok[:, n]])), 1) for n in range(64)],
                                    'within_8px_by_frame': within8(err, ok), 'starts': int(np.isfinite(x[:, 0, 0]).sum())}
    for K in (1, 4, 8):
        tr = track(R[f'open_K{K}_tokens'])
        err = gap(tr[..., :2], rp)
        row = {'median_px_by_frame': [round(float(np.nanmedian(err[:, n])), 1) for n in range(64)],
               'within_8px_by_frame': within8(np.where(np.isfinite(tr[..., 0]), err, np.inf), present)}
        for n in (1, 2, 4, 8, 16, 32, 64):
            v = err[:, n - 1][np.isfinite(err[:, n - 1])]
            row[f'n{n}'] = {'median_px': round(float(np.median(v)), 1), 'within_8px': round(float((v <= 8).mean()), 3),
                            'found': round(float(np.isfinite(tr[:, n - 1, 0]).mean()), 3)}
        for n in (f(8), f(16), f(32)):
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
    # 2. held keys: endpoint after f(16) frames against the maze rule (Player.steer: a held key turns him at once when
    #    the next tile that way is floor; otherwise he keeps his direction)
    kstarts = np.repeat(R['starts_open'][:60], 10, 0)
    held = track(R['keys_tokens'])
    end = held[:, f(16) - 1, :2]
    comply, eff_between, eff_within, speed, moved = [], [], [], [], []
    for j in range(60):
        e, s = kstarts[j * 10]
        p0, pm = real_pos(e, s - 1), real_pos(e, s - 1 - f(2))
        if not (np.isfinite(p0).all() and np.isfinite(pm).all()):
            continue
        cdir = dir_of(p0 - pm, 1.5 * KU * f(2) / 4)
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
                speed.append(np.hypot(*d) / f(16))
        means = [np.nanmean(ends[2 * k:2 * k + 2], 0) for k in range(5)]
        eff_between.append(np.nanmean([np.hypot(*(a - b)) for i, a in enumerate(means) for b in means[i + 1:]]))
        eff_within.append(np.nanmean([np.hypot(*(ends[2 * k] - ends[2 * k + 1])) for k in range(5)]))
    out['held_keys'] = {'moves_where_the_rule_says': round(float(np.mean(comply)), 3), 'n': len(comply),
                        f'moved_8px_in_{f(16)}_frames': round(float(np.mean(moved)), 3),
                        'speed_px_per_frame_median': round(float(np.nanmedian(speed)), 2), 'real_speed_px_per_frame': 1.25 * KU,
                        'endpoint_spread_between_keys_px': round(float(np.nanmedian(eff_between)), 1),
                        'endpoint_spread_same_key_px': round(float(np.nanmedian(eff_within)), 1)}
    out['held_keys_game_rule'] = {f'frame_{n}': {**held_readings(held[:, n - 1, :2], kstarts, real_pos, n),     # 30 game
                                                 'game_rule_on_real': rule_on_real(eps, real_pos, n)}           # updates,
                                  for n in sorted({f(15), 16})}                                                 # frame 16
    # 3. deaths and energizers against controls
    def onset(x):
        return int(np.argmax(x)) if x.any() else None
    d_ready, c_ready = R['deaths_ready'], R['control_ready']
    dreal = []
    for e, s in R['starts_deaths']:
        st = D.episode_fields(eps[e])['game_state'].numpy()[s:s + f(200)]
        dreal.append(onset(st == 1))
    out['deaths'] = {f'dream_ready_within_{f(200)}': round(float(d_ready.any(1).mean()), 3),
                     f'control_ready_within_{f(200)}': round(float(c_ready.any(1).mean()), 3),
                     'dream_ready_onset_median': float(np.median([onset(x) for x in d_ready if x.any()])) if d_ready.any() else None,
                     'real_ready_onset_median': float(np.median([x for x in dreal if x is not None])),
                     'n': len(d_ready), 'controls': len(c_ready)}
    pr = lambda tok: apply(sc, tok.reshape(-1, 81, 16), 'scared').reshape(tok.shape[:2])
    es, cs = pr(R['energizer_tokens']), pr(R['control_tokens'][:, :f(60)])
    a, b = f(6), f(40)
    real_sc = lambda starts: np.stack([dv['scared'][off[e] + s + a:off[e] + s + b] for e, s in starts]).any(1).mean()
    out['energizer'] = {f'dream_frightened_within_frames_{a}_{b}': round(float((es[:, a:b] > 0.5).any(1).mean()), 3),
                        f'control_frightened_within_frames_{a}_{b}': round(float((cs[:, a:b] > 0.5).any(1).mean()), 3),
                        f'real_energizer_frightened_{a}_{b}': round(float(real_sc(R['starts_energizer'])), 3),
                        f'real_control_frightened_{a}_{b}': round(float(real_sc(R['starts_control'])), 3),
                        'n': len(es), 'controls': len(cs)}
    (OUT / 'report.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    {'tokens': tokens, 'fit': fit, 'rollouts': rollouts, 'report': report, 'checks': checks, 'compare': compare}[sys.argv[1]]()
