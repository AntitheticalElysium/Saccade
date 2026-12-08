"""Interactive dreaming on the P1.5 checkpoint, before any demo training.

fps:     batch-1 self-fed loop as the T3 dream replay runs it (sampler, context commit, record, belief, outcome), with a
         random action per step, a uniform-random fixation chosen between the coarse and fine stages (the sampler's
         `choose` hook), and a full-frame display decode (TSP mean on all 81 cells, the fovea reconstruction over the
         fixated window, copied to the host as uint8). Per-component CUDA-synchronised timing, then an end-to-end pass
         with one synchronisation per frame. K = 1, 2, 4, 8 shortcut steps.
display: real DEV frames: TSP's mean decoded on all 81 cells from (the predicted belief, the frame's periphery tokens,
         lighting) against the true pixels, beside the periphery's own view (each cell's 3 x 3 acuity, upsampled); then
         32 self-fed steps from a real start with the recorded actions, decoded the same way, beside what really happened.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from saccade import chooser as CH, data as D, model as M, train as TR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'run'
CKPT = ROOT / 'artifacts/experiments/20261116_p15/run/ckpt_10.pt'   # P1.5 update 15,625
DEV = torch.device('cuda')
PREFIX = 16                                                           # real frames before the dream starts


def load():
    saved = torch.load(CKPT, map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    return model.eval(), cfg


def to_image(mean):
    """[..., 81, 147] pixel means in [-1, 1] -> uint8 [..., 63, 63, 3]."""
    x = ((mean.float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return x.reshape(*x.shape[:-2], 9, 9, 7, 7, 3).transpose(-4, -3).reshape(*x.shape[:-2], 63, 63, 3)


def render(model, bp, p, g, v, fix):
    """Display frame: TSP on every cell, the fovea reconstruction over the fixated window. bp [B, W]; p/g/v/fix [B, ...]."""
    allc = torch.arange(M.N, device=DEV).expand(len(p), -1)
    full = model.pixels.mean(model.tsp.predict(bp, p, v, allc))       # [B, 81, 147]
    cells = M.window(fix)
    fovea = model.pixels.mean(model.tsp.reconstruct(g, v, cells))     # [B, 9, 147]
    full = full.scatter(1, cells[..., None].expand_as(fovea), fovea.to(full.dtype))
    return to_image(full)


def prefix(cfg, episode=0, length=PREFIX, fixation=(4, 4)):
    eps = D.load_split(cfg)['dev']
    eps = [e for e in eps if e.T >= 256]
    recs = [[(episode, 1, t, *fixation) for t in range(length)]]
    return eps, TR.tensors(D.gather(eps, recs), DEV)


@torch.no_grad()
def warm_state(model, cfg, chunk, cut):
    """Real prefix -> (temporal cache, Mamba carry, predicted belief of the next frame, record state) as the dream replay."""
    den = model.denoiser
    frames, fs = chunk['frames'][:, :cut], chunk['fixation'][:, :cut]
    gen = torch.Generator(device=DEV).manual_seed(0)
    with TR.autocast(DEV, cfg):
        obs = model.perception(frames, fs)
        rin, states = model.record.scan(model.record.input(*obs.parts()[:2], fs), chunk['first'][:, :cut],
                                        model.record.zero(len(frames), DEV))
        embed = model.belief.percept_embed(obs, states)
        y, carry = model.belief(model.belief.tokens(embed, chunk['reward'][:, :cut], chunk['terminated'][:, :cut],
                                                    chunk['action'][:, :cut]), model.belief.initial(len(frames), DEV))
        pred = torch.cat([y[:, :1] * 0, y[:, 1::2][:, :-1]], 1)
        belief = model.belief.memory(pred)
        cache = den.new_cache()
        for t in range(cut):
            cache = M.context_pass(den, tuple(x[:, t:t + 1] for x in obs.parts()), chunk['prev_action'][:, t:t + 1],
                                   (belief[:, t:t + 1], rin[:, t:t + 1]), fs[:, t:t + 1], cache, cfg, gen)
    dims = [tuple(x.shape[2:]) for x in obs.parts()]
    return cache, carry, y[:, -1:], states[:, -1], dims, obs, pred


class Clock:
    def __init__(self, sync):
        self.sync, self.t, self.rows = sync, None, {}

    def __call__(self, name):
        if self.sync:
            torch.cuda.synchronize()
        now = time.perf_counter()
        if self.t is not None and name is not None:
            self.rows.setdefault(name, []).append(now - self.t)
        self.t = now


@torch.no_grad()
def step(model, cfg, state, action, pa, gen, clock, chooser=None, display=True):
    """One self-fed frame. state = [cache, carry, bp, record]; action: the command after this frame; pa: the previous."""
    den = model.denoiser
    cache, carry, bp, st = state
    first = torch.zeros(len(bp), 1, dtype=torch.bool, device=DEV)
    fix0 = torch.full((len(bp), 1, 2), 4, device=DEV, dtype=torch.long)
    pick = lambda p, v: CH.CENTRES.to(DEV)[torch.randint(49, (len(p),), device=DEV, generator=gen)][:, None]
    clock(None)
    with TR.autocast(DEV, cfg):
        cond = (model.belief.memory(bp), st[:, None])
        (z, fix) = M.sample(den, cfg['_dims'], pa, cond, fix0, cache, cfg, gen, choose=pick)
        clock('sample')
        if chooser is not None:
            chooser(z)
            clock('chooser_head')
        cache = M.context_pass(den, z, pa, cond, fix, cache, cfg, gen)
        clock('context_commit')
        _, st_ = model.record.scan(model.record.input(z[0], z[1], fix), first, st)
        e_z = model.belief.percept_embed(M.Percept(*z, fix), st_)
        clock('record_embed')
        h = model.outcome.features(bp[:, 0], e_z[:, 0]).float()
        reward = model.outcome.sample_reward(h, gen)
        done = torch.rand(len(h), device=DEV, generator=gen) > model.outcome.cont_logit(h, reward).float().sigmoid()
        clock('outcome')
        b_new, carry = model.belief(model.belief.tokens(e_z, reward[:, None], done[:, None], action), carry)
        clock('belief')
        image = None
        if display:
            image = render(model, bp[:, 0], z[0][:, 0], z[1][:, 0], z[2][:, 0], fix[:, 0]).cpu().numpy()
            clock('display_decode_to_host')
    return [cache, carry, b_new[:, 1:2], st_[:, 0]], image, (z, fix, reward, done)


def fps(steps_list=(1, 2, 4, 8), warm=50, timed=300):
    model, cfg = load()
    eps, chunk = prefix(cfg)
    head = CH.Head(cfg['fixation']['chooser']['history']).to(DEV).eval()
    H = cfg['fixation']['chooser']['history']
    chooser = lambda z: head((torch.zeros(1, H, 81, 16, device=DEV), torch.zeros(1, H * 29, device=DEV),
                              torch.zeros(1, dtype=torch.long, device=DEV)))
    report = {'gpu': torch.cuda.get_device_name(), 'checkpoint': str(CKPT.relative_to(ROOT)), 'batch': 1,
              'warm': warm, 'timed': timed, 'torch': torch.__version__}
    for K in steps_list:
        c = dict(cfg, edm=dict(cfg['edm'], sampler=dict(cfg['edm']['sampler'], steps=K)))
        cache, carry, bp, st, dims, _, _ = warm_state(model, c, chunk, PREFIX)
        c['_dims'] = dims
        gen = torch.Generator(device=DEV).manual_seed(K)
        rng = np.random.default_rng(K)
        state, pa = [cache, carry, bp, st], torch.zeros(1, 1, dtype=torch.long, device=DEV)
        res = {}
        for mode, sync in (('components', True), ('end_to_end', False)):
            clock = Clock(sync)
            frame = []
            for i in range(warm + timed):
                a = torch.as_tensor([[int(rng.integers(17))]], device=DEV)
                t0 = time.perf_counter()
                state, image, _ = step(model, c, state, a, pa, gen, clock, chooser if sync else None)
                torch.cuda.synchronize()
                if i >= warm:
                    frame.append(time.perf_counter() - t0)
                pa = a
            ms = lambda v: {'median_ms': 1000 * float(np.median(v)), 'p95_ms': 1000 * float(np.percentile(v, 95))}
            res[mode] = {'frame': ms(frame), 'fps_median': 1 / float(np.median(frame))}
            if sync:
                res[mode]['parts'] = {k: ms(v[warm:]) for k, v in clock.rows.items()}
        res['peak_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
        report[f'K{K}'] = res
        print(K, json.dumps(res), flush=True)
    (OUT / 'fps.json').write_text(json.dumps(report, indent=1) + '\n')


@torch.no_grad()
def display(episodes=(0, 1, 2, 3, 4, 5, 6, 7), length=96, dream_from=48, horizon=32):
    model, cfg = load()
    rows, strips = [], []
    gen = torch.Generator(device=DEV).manual_seed(0)
    for e in episodes:
        rng = np.random.default_rng(100 + e)
        eps = [x for x in D.load_split(cfg)['dev'] if x.T >= 256]
        fixes = CH.CENTRES[rng.integers(49, size=length)]
        recs = [[(e, 1, t, int(fixes[t, 0]), int(fixes[t, 1])) for t in range(length)]]
        chunk = TR.tensors(D.gather(eps, recs), DEV)
        cache, carry, bp, st, dims, obs, pred = warm_state(model, cfg, chunk, length)
        frames = chunk['frames'][0]
        with TR.autocast(DEV, cfg):
            img = render(model, pred[0], obs.p[0], obs.g[0], obs.v[0], obs.fix[0])          # [T, 63, 63, 3]
            allc = torch.arange(M.N, device=DEV).expand(length, -1)
            tsp_only = to_image(model.pixels.mean(model.tsp.predict(pred[0], obs.p[0], obs.v[0], allc)))
        cells = frames.reshape(length, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
        coarse = F.interpolate(torch.round(F.adaptive_avg_pool2d(cells, 3)), size=7, mode='nearest')
        coarse = coarse.reshape(length, 9, 9, 3, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape(length, 63, 63, 3)
        truth = frames.float()
        err = lambda x: ((x.float() - truth) / 127.5).square().reshape(length, 9, 7, 9, 7, 3).mean((2, 4, 5))  # per cell
        win = torch.zeros(length, 81, dtype=torch.bool, device=DEV).scatter(1, M.window(obs.fix[0]), True).reshape(length, 9, 9)
        for name, x in (('tsp_all_cells', tsp_only), ('display', img), ('periphery_view', coarse)):
            ec = err(x)
            rows.append({'episode': e, 'arm': name, 'map_mse': float(ec[:, :7].mean()), 'hud_mse': float(ec[:, 7:].mean()),
                         'fixated_mse': float(ec[win].mean()), 'unfixated_mse': float(ec[~win].mean())})
        if e < 3:
            pick = [8, 40, 80]
            strips.append(np.concatenate([np.concatenate([frames[t].cpu().numpy(), coarse[t].byte().cpu().numpy(),
                                                          tsp_only[t].cpu().numpy(), img[t].cpu().numpy()], 1) for t in pick], 0))
            # Self-fed from frame `dream_from`, recorded actions, uniform fixations; decoded beside the real future.
            cut = dream_from
            cache, carry, bp, st, dims, _, _ = warm_state(model, cfg, chunk, cut)
            cfg['_dims'] = dims
            state = [cache, carry, bp, st]
            dream, real = [], []
            for t in range(cut, min(cut + horizon, length)):
                state, image, _ = step(model, cfg, state, chunk['action'][:, t:t + 1], chunk['prev_action'][:, t:t + 1],
                                       gen, Clock(False))
                if (t - cut) % 4 == 3:
                    dream.append(image[0])
                    real.append(frames[t].cpu().numpy())
            strips.append(np.concatenate([np.concatenate(real, 1), np.concatenate(dream, 1)], 0))
    for i, s in enumerate(strips):
        cv2.imwrite(str(OUT / f'display_{i}.png'),
                    cv2.cvtColor(cv2.resize(s, (s.shape[1] * 4, s.shape[0] * 4), interpolation=cv2.INTER_NEAREST),
                                 cv2.COLOR_RGB2BGR))
    summary = {}
    for arm in ('tsp_all_cells', 'display', 'periphery_view'):
        sel = [r for r in rows if r['arm'] == arm]
        summary[arm] = {k: float(np.mean([r[k] for r in sel])) for k in ('map_mse', 'hud_mse', 'fixated_mse', 'unfixated_mse')}
    (OUT / 'display.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    {'fps': fps, 'display': display}[sys.argv[1]]()
