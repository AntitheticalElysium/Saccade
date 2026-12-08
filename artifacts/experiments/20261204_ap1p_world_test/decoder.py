"""Would a wider pixel head draw the sprites? (the user, 12-04: before making the decoder's width configurable by cell
size, investigate whether it would solve the issue; and are the resolution and the head's width tied?)

On AP1-P's frozen world (ckpt_10, teacher-forced: each real frame's tokens and the belief predicted before it, uniform
looks), fresh pixel heads -- the recipe's TSP feature MLP and PixelDecoder mean (saccade.model TSP, PixelDecoder) at
width W, the recipe's mean loss (squared error in [-1, 1]: train.py p1_losses, LOSSES G2) -- are fitted on 25 TRAIN
games, TSP on every cell and the fovea reconstruction on the look's window, then read on 8 DEV games by judge.py:
  W 256, 512, 1024 decoding the 288 px frame (256: the recipe's width, retrained alone: its allocation, or its width?)
  W 256, 1024 decoding the frame downscaled to 216 px (24 px cells) from the same tokens (resolution and width tied?)
  the run's own head, and a perfect 216 px frame (upscaled for the judge), as references.

    python -m artifacts.experiments.20261204_ap1p_world_test.decoder features|fit|read
"""
import copy
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from saccade import data as D, model as M, train as TR
from . import judge as J
from .dream import DEV, HERE, load

OUT = HERE / 'run' / 'decoder'
ARMS = {'w256_288': (256, 32), 'w512_288': (512, 32), 'w1024_288': (1024, 32), 'w256_216': (256, 24), 'w1024_216': (1024, 24)}
STEPS, BATCH = 6000, 16
POOL = ThreadPoolExecutor(8)


@torch.no_grad()
def game_features(model, cfg, eps, e, rng):
    """One game's frames through the frozen world: periphery p, glimpse g, lighting v, look, the belief predicted
    before each frame (fp16, host)."""
    ep = eps[e]
    L = ep.T + 1
    looks = D.fixation_prior(rng, (L,))
    st, carry, last, out = model.record.zero(1, DEV), model.belief.initial(1, DEV), None, {k: [] for k in 'pgvfb'}
    for a in range(0, L, 512):
        c = TR.tensors(D.gather(eps, [[(e, 1, t, *looks[t]) for t in range(a, min(a + 512, L))]]), DEV)
        with TR.autocast(DEV, cfg):
            obs = model.perception(c['frames'], c['fixation'])
            _, states = model.record.scan(model.record.input(*obs.parts()[:2], c['fixation']), c['first'], st)
            y, carry = model.belief(model.belief.tokens(model.belief.percept_embed(obs, states), c['reward'], c['terminated'],
                                                        c['action']), carry)
            pred = torch.cat([y[:, :1] * 0 if last is None else last, y[:, 1::2][:, :-1]], 1)
        st, last = states[:, -1], y[:, -1:]
        for k, x in zip('pgvfb', (obs.p, obs.g, obs.v, c['fixation'], pred)):
            out[k].append(x[0].cpu().numpy().astype(np.float16 if k != 'f' else np.int64))
    return {k: np.concatenate(v) for k, v in out.items()}


def features():
    model, cfg = load()
    S = D.load_split(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    for split, eps, n in (('train', S['train'], 25), ('dev', S['dev'], 8)):
        F = [game_features(model, cfg, eps, i, rng) for i in range(n)]
        np.savez(OUT / f'features_{split}.npz', **{k: np.concatenate([f[k] for f in F]) for k in F[0]},
                 offsets=np.r_[0, np.cumsum([len(f['p']) for f in F])])
        print(split, sum(len(f['p']) for f in F), flush=True)


def heads(cfg, W, n):
    c = copy.deepcopy(cfg)
    c['heads']['pixel_decoder']['hidden'], c['perception']['cell'] = W, n
    torch.manual_seed(0)
    return M.TSP(c).to(DEV), M.PixelDecoder(c).to(DEV)


def targets(frames, n):
    """uint8 frames [B, 288, 288, 3] -> per cell [B, 81, n n 3] in [-1, 1] at n px cells (cell_pixels' layout)."""
    if n != 32:
        frames = np.stack([cv2.resize(f, (9 * n, 9 * n), interpolation=cv2.INTER_AREA) for f in frames])
    x = torch.as_tensor(frames, device=DEV).float() / 127.5 - 1
    return x.reshape(len(x), 9, n, 9, n, 3).permute(0, 1, 3, 2, 4, 5).reshape(len(x), 81, n * n * 3)


def decode(tsp, pix, F, idx, n):
    """Display: TSP's mean on every cell, the fovea reconstruction over the look's window -> per cell [B, 81, n n 3]."""
    t = lambda k: torch.as_tensor(F[k][idx], device=DEV).float()
    p, g, v, b, fix = t('p'), t('g'), t('v'), t('b'), torch.as_tensor(F['f'][idx], device=DEV)
    allc = torch.arange(81, device=DEV).expand(len(idx), -1)
    full = pix.mean(tsp.predict(b, p, v, allc))
    cells = M.window(fix)
    return full, pix.mean(tsp.reconstruct(g, v, cells)), cells


def frames_at(eps, offsets, idx):
    """Global frame indices -> uint8 frames (decoded in threads)."""
    g = np.searchsorted(offsets, idx, side='right') - 1
    return np.stack(list(POOL.map(lambda q: D.frames_of(eps[q[0]], q[1], q[1])[0], zip(g, idx - offsets[g]))))


def fit():
    model, cfg = load()
    S = D.load_split(cfg)
    F = dict(np.load(OUT / 'features_train.npz'))
    off, N = F['offsets'], len(F['p'])
    out = {}
    for name, (W, n) in ARMS.items():
        tsp, pix = heads(cfg, W, n)
        params = list(tsp.parameters()) + list(pix.mean.parameters())
        opt = torch.optim.AdamW(params, 1e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=0.05)
        rng = np.random.default_rng(0)
        for s in range(STEPS):
            idx = rng.integers(N, size=BATCH)
            y = targets(frames_at(S['train'][:25], off, idx), n)
            full, rec, cells = decode(tsp, pix, F, idx, n)
            loss = (full - y).square().mean() + (rec - y.gather(1, cells[..., None].expand(-1, -1, y.shape[-1]))).square().mean()
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
            if s % 1000 == 999:
                print(name, s + 1, round(float(loss), 5), flush=True)
        torch.save({'tsp': tsp.state_dict(), 'pix': pix.state_dict(), 'W': W, 'n': n}, OUT / f'{name}.pt')
        out[name] = float(loss)
    (OUT / 'fit.json').write_text(json.dumps(out, indent=1) + '\n')


def image(cells, n):
    """Per cell [B, 81, n n 3] in [-1, 1] -> uint8 [B, 288, 288, 3] (upscaled when n < 32)."""
    x = ((cells.float().clamp(-1, 1) + 1) * 127.5).round().byte().reshape(len(cells), 9, 9, n, n, 3)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(len(cells), 9 * n, 9 * n, 3).cpu().numpy()
    return x if n == 32 else np.stack([cv2.resize(f, (288, 288), interpolation=cv2.INTER_LINEAR) for f in x])


@torch.no_grad()
def read():
    """Each head's display on DEV frames (every 4th frame of 8 games), read by the judge against the real frame. Streams
    512 frames at a time (holding every image at once ran out of host memory)."""
    model, cfg = load()
    S = D.load_split(cfg)
    F = dict(np.load(OUT / 'features_dev.npz'))
    off = F['offsets']
    idx = np.arange(0, len(F['p']), 4)
    ref = dict(np.load(HERE / 'run' / 'reference.npz'))
    truth = np.concatenate([J.truth(D.episode_fields(S['dev'][g]))['score'] for g in range(8)])
    def judge(frames):
        parts = list(POOL.map(lambda c: J.features(c, ref), [frames[a:a + 64] for a in range(0, len(frames), 64)]))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    sources = {'run_head': (model.tsp, model.pixels, 32)}
    for name in ARMS:
        sd = torch.load(OUT / f'{name}.pt', map_location=DEV)
        tsp, pix = heads(cfg, sd['W'], sd['n'])
        tsp.load_state_dict(sd['tsp']), pix.load_state_dict(sd['pix'])
        sources[name] = (tsp.eval(), pix.eval(), sd['n'])
    sources['perfect_216'] = None
    acc = {name: {'hit': {k: [] for k in J.SPRITES}, 'score': [], 'pellets': [], 'mse': []} for name in sources}
    keep = [100, 400, 900, 1500, 2500]
    samples = {name: [] for name in sources}
    for a in range(0, len(idx), 512):
        sl = idx[a:a + 512]
        real = frames_at(S['dev'][:8], off, sl)
        R = judge(real)
        for name, src in sources.items():
            if src is None:
                imgs = np.stack([cv2.resize(cv2.resize(f, (216, 216), interpolation=cv2.INTER_AREA), (288, 288), interpolation=cv2.INTER_LINEAR) for f in real])
            else:
                tsp, pix, n = src
                with TR.autocast(DEV, cfg):
                    full, rec, cells = decode(tsp, pix, F, sl, n)
                    full = full.scatter(1, cells[..., None].expand_as(rec), rec.to(full.dtype))
                imgs = image(full, n)
            X = judge(imgs)
            A_ = acc[name]
            for k in J.SPRITES:
                has = np.isfinite(R[k][:, 0, 0])
                A_['hit'][k].append((np.hypot(X[k][:, 0, 0] - R[k][:, 0, 0], X[k][:, 0, 1] - R[k][:, 0, 1]) <= 8)[has])
            A_['score'].append(X['score'] == truth[sl])
            A_['pellets'].append((X['pellets'] == R['pellets']).ravel())
            A_['mse'].append(float((((imgs.astype(np.float32) - real) / 127.5) ** 2).mean()))
            samples[name] += [imgs[j - a] for j in keep if a <= j < a + len(sl)]
        print('read', a + len(sl), 'of', len(idx), flush=True)
    out = {}
    for name, A_ in acc.items():
        row = {f'{k}_within_8px': round(float(np.concatenate(A_['hit'][k]).mean()), 3) for k in J.SPRITES}
        row.update(score_read=round(float(np.concatenate(A_['score']).mean()), 3), pellets_agree=round(float(np.concatenate(A_['pellets']).mean()), 3),
                   pixel_mse=round(float(np.mean(A_['mse'])), 5))
        out[name] = row
        print(name, row, flush=True)
        np.save(OUT / f'sample_{name}.npy', np.stack(samples[name]))
    (OUT / 'read.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    {'features': features, 'fit': fit, 'read': read}[sys.argv[1]]()
