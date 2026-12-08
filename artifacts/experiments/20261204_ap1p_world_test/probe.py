"""Where a sprite's position is lost on the way to the display (the teacher-forced decode shows smudges for moving
sprites). On real DEV play frames, a sprite's centre (judge.py's detector) within the 3 x 3-cell neighbourhood of its
cell (0..96 px; the neighbourhood is given) is probed from each stage of the periphery path:
  input   the periphery's own input, each cell pooled to 3 x 3 and rounded (Perception.forward), 9 cells x 27
  token   the periphery tokens of those 9 cells (9 x 16)
  belief  the belief predicted before the frame (what TSP reads beside the token), 256
  both    token and belief together (TSP's own inputs)
and, on the frames where the sprite's own cell is inside the look's window, its position within that cell (0..32 px)
from that cell's pooled input (27), periphery token (16) and glimpse token (64: the fovea's full-resolution path).
An MLP probe (2 x 256, GELU, MSE, AdamW) is fitted on 7 games and read on 3 others; the mean position is the
chance level. A position the token keeps but the display loses is the decoder's; one the input keeps but the token
loses is the encoder's.

    python -m artifacts.experiments.20261204_ap1p_world_test.probe
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, train as TR
from . import judge as J
from .dream import DEV, HERE, load

GAMES = 10
SPRITES = ('pacman', 'blinky', 'pinky', 'inky', 'clyde')


@torch.no_grad()
def collect(model, cfg, eps, i, rng):
    ep = eps[i]
    tr = J.truth(D.episode_fields(ep))
    L = ep.T + 1
    recs = [[(i, 1, t, *D.fixation_prior(rng, ())) for t in range(L)]]
    parts, pes, frames = [], [], []
    for a in range(0, L, 512):
        g = D.gather(eps, [recs[0][a:a + 512]])
        fr = g.pop('frames')
        frames.append(fr[0])
        with TR.autocast(DEV, cfg):
            pes.append(model.perception(torch.as_tensor(fr).to(DEV), torch.as_tensor(g['fixation'], device=DEV)).parts())
        parts.append(g)
    frames = np.concatenate(frames)
    c = TR.tensors({k: np.concatenate([g[k] for g in parts], 1) for k in parts[0]}, DEV)
    with TR.autocast(DEV, cfg):
        obs = M.Percept(*(torch.cat(z, 1) for z in zip(*pes)), c['fixation'])
        st, carry, last, preds = model.record.zero(1, DEV), model.belief.initial(1, DEV), None, []
        for a in range(0, L, 512):                                     # in pieces, states carried (dream.py warm)
            sl = slice(a, min(a + 512, L))
            o = M.Percept(*(x[:, sl] for x in obs.parts()), c['fixation'][:, sl])
            _, states = model.record.scan(model.record.input(*o.parts()[:2], o.fix), c['first'][:, sl], st)
            y, carry = model.belief(model.belief.tokens(model.belief.percept_embed(o, states), c['reward'][:, sl],
                                                        c['terminated'][:, sl], c['action'][:, sl]), carry)
            preds.append(torch.cat([y[:, :1] * 0 if last is None else last, y[:, 1::2][:, :-1]], 1).float().cpu())
            st, last = states[:, -1], y[:, -1:]
        pred = torch.cat(preds, 1)[0].numpy()
    tok = obs.p[0].float().cpu().numpy().reshape(L, 9, 9, -1)
    glim = obs.g[0].float().cpu().numpy()                               # [L, 9, 64], window order
    look = c['fixation'][0].cpu().numpy()
    pooled = np.concatenate([torch.round(F.adaptive_avg_pool2d(
        torch.as_tensor(frames[a:a + 256]).reshape(-1, 9, 32, 9, 32, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 32, 32).float(), 3))
        .reshape(-1, 9, 9, 27).numpy() / 127.5 - 1 for a in range(0, L, 256)])
    rows = {k: [] for k in SPRITES}
    play = np.flatnonzero(tr['state'] == 0)
    for t in play:
        f = frames[t]
        maze = f[24:272, J.PAD:J.PAD + 224]
        for k in SPRITES:
            b = J.blobs(J.near(maze, J.COLOURS[k], J.TOL[k]), J.MIN_AREA[k], J.PAD, 24)
            if len(b) != 1:
                continue
            x, yy, _ = b[0]
            cr, cc = int(yy // 32), int(x // 32)
            if not (1 <= cr <= 7 and 1 <= cc <= 7):
                continue
            sl = (slice(cr - 1, cr + 2), slice(cc - 1, cc + 2))
            dr, dc = cr - look[t, 0] + 1, cc - look[t, 1] + 1                # the cell's place in the window, if inside
            g = glim[t, dr * 3 + dc] if 0 <= dr < 3 and 0 <= dc < 3 else None
            rows[k].append((i, np.r_[x - (cc - 1) * 32, yy - (cr - 1) * 32], pooled[t][sl].ravel(), tok[t][sl].ravel(), pred[t],
                            g, pooled[t][cr, cc], tok[t][cr, cc]))
    return rows


def fit(X, Y, Xt, Yt, steps=3000):
    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Xt = (torch.as_tensor((a - mu) / sd, dtype=torch.float32, device=DEV) for a in (X, Xt))
    Y, Yt = (torch.as_tensor(a, dtype=torch.float32, device=DEV) for a in (Y, Yt))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(),
                              torch.nn.Linear(256, 2)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for s in range(steps):
        idx = torch.randint(len(X), (512,), device=DEV)
        loss = F.mse_loss(net(X[idx]), Y[idx])
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        err = (net(Xt) - Yt).norm(dim=-1).cpu().numpy()
    return {'rmse_px': float(np.sqrt((err ** 2).mean())), 'median_px': float(np.median(err)), 'within_4px': float((err <= 4).mean())}


def main():
    model, cfg = load()
    eps = D.load_split(cfg)['dev']
    rng = np.random.default_rng(7)
    rows = {k: [] for k in SPRITES}
    for i in range(GAMES):
        for k, v in collect(model, cfg, eps, i, rng).items():
            rows[k] += v
        print('collected', i, {k: len(v) for k, v in rows.items()}, flush=True)
    out = {}
    for k, r in rows.items():
        game = np.array([x[0] for x in r])
        Y = np.stack([x[1] for x in r])
        test = game >= 7
        res = {'train': int((~test).sum()), 'test': int(test.sum()),
               'chance_rmse_px': float(np.sqrt(((Y[test] - Y[~test].mean(0)) ** 2).sum(-1).mean()))}
        feats = {'input': np.stack([x[2] for x in r]), 'token': np.stack([x[3] for x in r]), 'belief': np.stack([x[4] for x in r])}
        feats['both'] = np.concatenate([feats['token'], feats['belief']], 1)
        for name, X in feats.items():
            res[name] = fit(X[~test], Y[~test], X[test], Y[test])
        w = np.array([x[5] is not None for x in r])                      # own cell inside the window
        Yc = Y[w] - 32                                                   # within the own cell
        res['window_frames'] = {'train': int((w & ~test).sum()), 'test': int((w & test).sum()),
                                'chance_rmse_px': float(np.sqrt(((Yc[test[w]] - Yc[~test[w]].mean(0)) ** 2).sum(-1).mean()))}
        for name, X in {'cell_input': np.stack([x[6] for x in r])[w], 'cell_token': np.stack([x[7] for x in r])[w],
                        'cell_glimpse': np.stack([x[5] for x in r if x[5] is not None])}.items():
            res['window_frames'][name] = fit(X[~test[w]], Yc[~test[w]], X[test[w]], Yc[test[w]])
        out[k] = res
        print(k, json.dumps(res), flush=True)
    (HERE / 'run' / 'probe.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
