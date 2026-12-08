"""Frozen replay of exactly the main-pass corruption law at the T3 writer."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent


class NoisyBank(T3.Memory):
    def __init__(self, den, cfg):
        super().__init__(den, T3.PL.load()['code'].W, cfg['edm']['shortcut'])
        self.scale = None

    def empty(self, n):
        state = super().empty(n)
        state['pend_scale'] = torch.ones_like(state['pend_ok'], dtype=torch.float32)
        return state

    def solve(self, i, keys, vals, wts, wrote, *args, **kw):
        if self.scale is not None:
            wrote = wrote & (self.scale > 0)
            wts = torch.where(wrote, wts * self.scale, 1.)
        return super().solve(i, keys, vals, wts, wrote, *args, **kw)

    def layer(self, i, h, run):
        self.scale = run['extended_scale']
        try:
            answer = super().layer(i, h, run)
        finally:
            self.scale = None
        bk = run['bank'][i]
        bk['unscaled_wts'] = bk['wts']
        bk['wrote'] = bk['wrote'] & (run['extended_scale'] > 0)
        bk['wts'] = torch.where(bk['wrote'], bk['wts'] * run['extended_scale'], 1.)
        return answer

    def next_state(self, run):
        state = super().next_state(run)
        state['pend_scale'] = run['frame_scale'][:, run['js'] - self.window:]
        return state


class NoisyContext:
    def __init__(self, mode, saved):
        self.mode = mode
        self.cfg = saved['cfg']
        self.seed = saved['world_seed']
        self.base = saved['state']['update']
        self.micro = self.cfg['data']['accumulate_at_64']
        self.count = 0
        self.hist = torch.zeros(2, 8, device=T3.DEV, dtype=torch.long)
        self.by_level = torch.zeros(2, 8, 8, device=T3.DEV, dtype=torch.float64)
        self.ramp_avg, self.pure, self.frames = 0., 0, 0

    def __call__(self, den, x0, pa, memory, fix, episode, valid, pos, state, _boot, gen,
                 grad=False, diag=False, capture_read_factors=False):
        assert not grad
        mem, p = den.t3, T3.CTX_P
        u, mi = divmod(self.count, self.micro)
        self.count += 1
        k = den.k_max
        rows = np.array_split(T3.TR.bootstrap_rows(self.cfg, self.seed, self.base + u + 1), self.micro)[mi]
        assert len(rows) == len(valid)
        bootstrap = torch.as_tensor(rows, device=T3.DEV)
        shape = valid.shape
        level_gen = torch.Generator(device=T3.DEV).manual_seed(1106017 + 1000003 * (u+1) + 1009 * mi)
        levels = [T3.M.shortcut_levels(shape, k, bootstrap, T3.DEV, level_gen) for _ in range(2)]
        tau = tuple(s.float()/k for s, _ in levels)
        frac = (tau[0], tau[1], tau[0])
        noise = [torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen) for x in x0]
        z = []
        for x, n, alpha in zip(x0, noise, frac):
            t = alpha.reshape(*shape, *([1] * (x.ndim - 2)))
            z.append((1 - t) * n + t * x)
        code = tuple(T3.M.shortcut_code(s, e, k) for s, e in levels)
        a, b = mem.sc['ramp']
        scale = {'noisy': torch.ones_like(tau[0]), 'signal': tau[0], 'ramp': a * tau[0] + b}[self.mode]
        admitted_frames = valid[:, p:]
        for i, (signals, _) in enumerate(levels):
            self.hist[i] += torch.bincount(signals[:, p:][admitted_frames], minlength=k)
        self.frames += int(admitted_frames.sum())
        self.ramp_avg += float((scale[:, p:] * admitted_frames).sum())
        self.pure += int(((tau[0][:, p:] == 0) & admitted_frames).sum())
        carry_scale = torch.cat((state['pend_scale'], scale[:, p:]), 1)
        run = {'mode': 'clean', 'grad': False, 'shape': tuple(shape), 'state': state, 'pos': pos, 'fix': fix,
               'uid': episode, 'valid': valid, 'rvalid': valid, 'js': valid.shape[1] - p, 'boot': None, 'diag': diag,
               'reads': [None] * len(mem.banks), 'bank': [None] * len(mem.banks),
               'capture_read_factors': capture_read_factors,
               'frame_scale': scale, 'extended_scale': carry_scale}
        mem.run = run
        ck, den.checkpoint = den.checkpoint, False
        try:
            with torch.no_grad():
                den(tuple(z), code, pa, memory, fix, episode, valid)
        finally:
            den.checkpoint = ck
        for bank, payload in enumerate(run['bank']):
            weights = payload['unscaled_wts'][:, mem.window + p:][admitted_frames]
            for i, (signals, _) in enumerate(levels):
                self.by_level[i,bank] += torch.bincount(signals[:, p:][admitted_frames],
                                                        weights=weights.double(), minlength=k)
        run['mode'] = 'train'
        run['new_state'] = mem.next_state(run)
        return run


def install(model, cfg):
    return T3.install(model, cfg, memory_factory=NoisyBank)


def compare():
    path = HERE / 'run'
    with np.load(path/'eval_clean.npz') as clean:
        ep = clean['ep']
        draws = np.random.default_rng(291130).integers(1 << 30, size=(6000, len(np.unique(ep))))
        kinds = ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose', 'new',
                 'recent_return', 'previous_still', 'previous_moved', 'glimpse', 'lighting',
                 's0_archived_exact_pose', 's0_archived_unseen_pose')
        out = {}
        for m in ('clean', 'noisy', 'signal', 'ramp'):
            with np.load(path/f'eval_{m}.npz') as cur:
                for k in ('ep', 'ts', 'count_archived', 'count_archived_exact_pose', 'count_archived_unseen_pose'):
                    np.testing.assert_array_equal(cur[k], clean[k])
                out[m] = {
                    'vs_clean': {k: T3.paired(cur['memory/'+k], clean['memory/'+k], ep, draws) for k in kinds},
                    'vs_empty': {k: T3.paired(cur['memory/'+k], cur['empty/'+k], ep, draws) for k in kinds},
                    'empty_vs_clean_empty': T3.paired(cur['empty/full'], clean['empty/full'], ep, draws),
                }
    (HERE/'comparison.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'compare':
        compare()
    else:
        model = T3.OUT/'model_3000.pt'
        T3.OUT = HERE/'run'
        if mode == 'clean':
            T3.evaluate(model, mode)
        else:
            saved = torch.load(T3.ROOT/T3.CFG['start'], map_location='cpu', mmap=True, weights_only=False)
            ctx = NoisyContext(mode, saved)
            del saved
            T3.context_pass = ctx
            T3.evaluate(model, mode, install_fn=install)
            hist = dict(signals=ctx.hist.tolist(), frames=ctx.frames, pure_physical=ctx.pure,
                        mean_multiplier=ctx.ramp_avg/ctx.frames,
                        original_head_mean_by_level=(ctx.by_level / ctx.hist[:,None].clamp_min(1)).tolist())
            (HERE/f'{mode}_noise.json').write_text(json.dumps(hist, indent=2)+'\n')
