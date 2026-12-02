"""Fit only the existing gated read-in to the fixed, directly addressed values."""

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from .experiment import FastBank, HERE, T3, save


NATIVE = T3.OUT / 'eval_update_3000.npz'
HEADS = HERE / 'read_heads.pt'


class Head(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.gate = nn.Parameter(bank.gate.detach().clone())
        self.out = copy.deepcopy(bank.out)


class Fit(FastBank):
    def __init__(self, spool):
        super().__init__('active')
        self.spool = Path(spool)
        self.samples = None
        self.n_requests = 0

    def capture(self, den, cfg, x0, args, memory):
        self.den, self.cfg = den, cfg
        flat, self.spec = tree_flatten((x0, args, memory))
        if self.samples is None:
            ev = T3.CFG['eval']
            per_stream = len(range(T3.CTX_P + 2, T3.CTX_P + 64, ev['every']))
            capacity = (ev['chunks'] - ev['warm']) * cfg['data']['streams'] * per_stream
            self.bfloat = [x.dtype == torch.bfloat16 for x in flat]
            self.samples = []
            for i, (x, bf16) in enumerate(zip(flat, self.bfloat)):
                prototype = torch.empty(0, dtype=torch.uint16 if bf16 else x.dtype)
                self.samples.append(np.lib.format.open_memmap(
                    self.spool / f'{i}.npy', mode='w+', dtype=prototype.numpy().dtype,
                    shape=(capacity, *x.shape[1:])))
        end = self.n_requests + len(flat[0])
        for dest, x, bf16 in zip(self.samples, flat, self.bfloat):
            src = x.detach().cpu().contiguous()
            if bf16:
                src = src.view(torch.uint16)
            dest[self.n_requests:end] = src.numpy()
        self.n_requests = end

    def training_batch(self, ids):
        fields = []
        for src, bf16 in zip(self.samples, self.bfloat):
            x = torch.from_numpy(src[ids])
            fields.append((x.view(torch.bfloat16) if bf16 else x).to(T3.DEV))
        return tree_unflatten(fields, self.spec)

    def fit(self):
        self.lanes.clear()
        den = self.den
        den.t3_eval = None
        den.requires_grad_(False)
        mem = den.t3
        assert self.n_requests >= 16
        for field in self.samples:
            field.flush()
        heads = nn.ModuleList([Head(bank) for bank in mem.banks]).to(T3.DEV)
        heads.requires_grad_(True)
        opt = torch.optim.AdamW(heads.parameters(), lr=3e-4)
        ng = torch.Generator(device=T3.DEV).manual_seed(291127)
        rng = np.random.default_rng(291127)
        sc = self.cfg['edm']['shortcut']
        k = sc['k_max']
        saved = []
        batch = 16
        for step in range(160):
            ids = rng.choice(self.n_requests, batch, replace=False)
            x0, args, reads = self.training_batch(ids)
            levels = torch.full((batch, x0[0].shape[1]), sc['context_signal'], dtype=torch.long, device=T3.DEV)
            levels[:, -1] = torch.as_tensor(rng.choice(T3.LEVELS, batch), device=T3.DEV)
            codes = T3.M.shortcut_code(levels, torch.full_like(levels, k.bit_length() - 1), k)
            frac = [levels.float().view(*levels.shape, *[1] * (x.ndim - 2)) / k for x in x0]
            noise = [torch.randn(x.shape, device=x.device, generator=ng) for x in x0]
            noisy = tuple(((1 - f) * e + f * x.float()).to(x.dtype) for x, e, f in zip(x0, noise, frac))
            mem.run = {'mode': 'eval', 'reads': [{batch: r} for r in reads], 'target_heads': heads}
            opt.zero_grad(set_to_none=True)
            with T3.TR.autocast(T3.DEV, self.cfg):
                pred = den(noisy, (codes, codes), *args)
                ramp = sc['ramp'][0] * levels[:, -1] / k + sc['ramp'][1]
                loss = sum((((y[:, -1].float() - x[:, -1].float()).square().flatten(1).sum(-1)) * ramp).mean()
                           for y, x in zip(pred, x0))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
            opt.step()
            if step % 20 == 0 or step == 159:
                row = {'step': step + 1, 'denoising_loss': float(loss.detach()), 'head_gradient_norm': float(norm)}
                print('read-in fit', row, flush=True)
                saved.append(row)
        mem.run = None
        torch.save(heads.state_dict(), HEADS)
        save('fit', {'training_requests': self.n_requests, 'steps': 160, 'batch': batch, 'log': saved})


class Judge(FastBank):
    modes = ('world_write', 'adapted', 'adapted_empty')

    def __init__(self):
        super().__init__('active')
        self.heads = None

    def target_heads(self, mode, mem):
        if mode not in ('adapted', 'adapted_empty'):
            return None
        if self.heads is None:
            self.heads = nn.ModuleList([Head(bank) for bank in mem.banks]).to(T3.DEV)
            self.heads.load_state_dict(torch.load(HEADS, map_location=T3.DEV, weights_only=True))
            self.heads.requires_grad_(False)
        return self.heads

    def __call__(self, mem, run, archive, labels, choices):
        real = super().__call__(mem, run, archive, labels, choices)
        real['adapted'] = real['world_write']
        empty = []
        for native in run['reads_slots']:
            slots = native.clone()
            slots[:, :, self.place.cells] = 0
            empty.append(mem.tokens(slots, run['fix']))
        real['adapted_empty'] = empty
        return real


def judge_report(path):
    with np.load(path) as a, np.load(NATIVE) as ref:
        assert all(np.array_equal(a[k], ref[k]) for k in ref.files)
        ep = a['ep']
        draw = np.random.default_rng(291126).integers(1 << 30, size=(6000, len(np.unique(ep))))
        comparisons = (('adapted', 'memory'), ('adapted', 'world_write'), ('adapted', 'adapted_empty'),
                       ('world_write', 'memory'), ('adapted_empty', 'memory'))
        metrics = ('archived', 'archived_unseen_pose', 'archived_exact_pose', 'new',
                   'previous_still', 'previous_moved', 'recent_return', 'full')
        result = {}
        for x, y in comparisons:
            result[f'{x}_vs_{y}'] = {k: T3.paired(a[f'{x}/{k}'], a[f'{y}/{k}'], ep, draw) for k in metrics}
        save('adaptation_results', result)


if __name__ == '__main__':
    checkpoint = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'adaptation'
    if sys.argv[1] == 'fit':
        T3.CFG['eval']['chunks'] = 8
        with tempfile.TemporaryDirectory(prefix='read-fit-', dir=HERE) as spool:
            probe = Fit(spool)
            T3.evaluate(checkpoint, 'train_capture', read_probe=probe)
            print('Captured', probe.n_requests, 'TRAIN requests on disk', flush=True)
            probe.fit()
    elif sys.argv[1] == 'judge':
        T3.evaluate(checkpoint, 'adapted', read_probe=Judge())
        judge_report(T3.OUT / 'eval_adapted.npz')
    else:
        raise ValueError(sys.argv[1])
