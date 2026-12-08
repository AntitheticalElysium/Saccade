"""Frozen T3 values in a single world-addressed HaSH bank, with cost and parity probes."""

import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent
PANEL = T3.OUT / 'eval_update_3000.npz'


def parity():
    """Check shared regularized normal equations with eight payloads and one write policy."""
    torch.manual_seed(29)
    dtype = torch.float64
    keys = (torch.randn(18, 36, dtype=dtype) / 6).requires_grad_()
    values = torch.randn(18, 8, 16, dtype=dtype).requires_grad_()
    logits = torch.randn(18, dtype=dtype).requires_grad_()
    queries = torch.randn_like(keys)
    prior = torch.randn(36, 8, 16, dtype=dtype)
    lam = .001
    eye = lam * torch.eye(keys.shape[1], dtype=dtype)

    def apply(y, start):
        xw = keys * logits.exp()[:, None]
        grams = eye + torch.cumsum(torch.einsum('ti,tj->tij', keys, xw), 0)
        rhs = lam * start + torch.cumsum(xw[..., None] * y[:, None], 0)
        return torch.einsum('ti,tij->tj', queries, torch.linalg.solve(grams, rhs))

    separate = torch.stack([apply(values[:, i], prior[:, i]) for i in range(8)], 1)
    shared = apply(values.flatten(1), prior.flatten(1)).unflatten(-1, (8, 16))
    target = torch.randn_like(shared)
    loss = lambda x: (x - target).square().mean()
    g_ref = torch.autograd.grad(loss(separate), (keys, values, logits))
    g_new = torch.autograd.grad(loss(shared), (keys, values, logits))
    errors = {'read': float((separate - shared).detach().abs().max())}
    for name, a, b in zip(('key_gradient', 'value_gradient', 'shared_weight_gradient'), g_ref, g_new):
        errors[name] = float((a - b).norm() / a.norm())
    assert max(errors.values()) < 1e-10, errors
    (HERE / 'parity.json').write_text(json.dumps(errors, indent=2) + '\n')
    print(json.dumps(errors, indent=2))


class SharedPlaceBank:
    modes = ('world_write',)

    def __init__(self):
        self.place = None
        self.lanes = {}
        self.timings = []
        self.nt = 0
        self.resets = 0

    def make_place(self, mem):
        hash_experiment = importlib.import_module('artifacts.experiments.20261128_hash_finetune.hash')
        parts = T3.PL.load()
        return hash_experiment.HaSH(SimpleNamespace(W=mem.width, blocks=[]), parts).to(T3.DEV)

    def frame_inputs(self, mem, run):
        place = self.place
        p, B, L = T3.CTX_P, *run['uid'].shape
        steps = L - p
        src = slice(p - 1, L - 1)
        donor_pos = torch.cat((run['state']['pend_pos'], run['pos'][:, p:]), 1)[:, src]
        queries = run['pos'][:, p:]
        poses, inv = torch.unique(torch.cat((donor_pos, queries), 1).flatten(0, 1), dim=0, return_inverse=True)
        key_ids, key_vals = place.code(poses)
        write_idx, read_idx = inv.reshape(B, 2 * steps).split(steps, 1)
        banks = run['bank']
        values = torch.cat([b['vals'][:, src].unflatten(-1, (T3.SLOTS, mem.c))[:, :, place.cells] for b in banks], -1).float()
        wrote = banks[0]['wrote'][:, src]
        return donor_pos, key_ids, key_vals, write_idx, read_idx, values, wrote

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        torch.cuda.synchronize()
        started = time.perf_counter()
        if self.place is None:
            self.place = self.make_place(mem)
            assert torch.equal(self.place.Wc, mem.code)
        place = self.place
        p, B, L = T3.CTX_P, *run['uid'].shape
        steps = L - p
        banks = run['bank']
        value_width = len(banks) * mem.c
        idx_lane = run['microbatch']
        if idx_lane not in self.lanes:
            self.lanes[idx_lane] = place.empty(B, value_width)
        state = self.lanes[idx_lane]
        P, W, uid = state['P'], state['W'], state['uid']
        _, key_ids, key_vals, write_idx, read_idx, values, wrote = self.frame_inputs(mem, run)
        out = torch.zeros(B, L, place.nW, value_width, device=W.device)
        top = torch.arange(place.nW, device=W.device)[None].expand(B, -1)
        eye = torch.eye(place.Nh, device=W.device, dtype=torch.float64) / place.eps2
        for step in range(steps):
            target = step + p
            valid = run['valid'][:, target]
            reset = valid & (uid != run['uid'][:, target])
            if bool(reset.any()):
                self.resets += int(reset.sum())
                W[reset], P[reset], uid[reset] = 0, eye, run['uid'][reset, target]
            accepted = wrote[:, step]
            if bool(accepted.any()):
                r = write_idx[:, step]
                h_i, h_v = key_ids[r], key_vals[r]
                prior = place.recall(W, h_i, h_v)
                place.write(W, P, h_i, h_v, values[:, step], prior, top, accepted)
            r = read_idx[:, step]
            out[:, target] = place.recall(W, key_ids[r], key_vals[r]) * valid[:, None, None]
        run['world_values'] = out
        torch.cuda.synchronize()
        self.timings.append({'lanes': B, 'steps': steps, 'seconds': time.perf_counter() - started})
        self.nt += B * steps

    def __call__(self, mem, run, _archive, _labels, _choices):
        aligned = run['world_values'].unflatten(-1, (len(mem.banks), mem.c))
        values = []
        for i, native in enumerate(run['reads_slots']):
            slots = native.clone()
            slots[:, :, self.place.cells] = aligned[:, :, :, i]
            values.append(mem.tokens(slots, run['fix']))
        return {'world_write': values}


def report(out, state):
    with np.load(out) as data, np.load(PANEL) as baseline:
        assert all(np.array_equal(data[key], baseline[key]) for key in baseline.files)
        ep = data['ep']
        draw = np.random.default_rng(291126).integers(1 << 30, size=(6000, len(np.unique(ep))))
        metrics = ('archived', 'archived_exact_pose', 'archived_unseen_pose', 'archived_changed_written',
                   's0_archived_unseen_pose', 'new', 'previous_still', 'previous_moved', 'recent_return', 'full')
        summaries = {}
        for ref in ('memory', 'empty', 'oracle'):
            summaries[f'world_write_vs_{ref}'] = {
                k: T3.paired(data[f'world_write/{k}'], data[f'{ref}/{k}'], ep, draw) for k in metrics}
        summaries['panel'] = {'episodes': int(len(np.unique(ep))), 'requests': len(ep)}
    timings = state.timings[2:]
    per_frame = sum(r['seconds'] for r in timings) / sum(r['lanes'] * r['steps'] for r in timings)
    summaries.update(native_parity=True, frames=state.nt, resets=state.resets,
                     forward_ms_per_frame=1000 * per_frame,
                     forward_hours_per_25_6m=per_frame * 25_600_000 / 3600,
                     replay_peak_gib=torch.cuda.max_memory_allocated() / 2**30, timings=state.timings)
    (HERE / 'replay.json').write_text(json.dumps(summaries, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


def current_cost():
    """Time full current HaSH on the actual schedule's two update shapes."""
    hash_experiment = importlib.import_module('artifacts.experiments.20261128_hash_finetune.hash')
    hash_experiment.OUT = HERE / 'cost_logs'
    got = {}
    path = HERE / 'current_cost.json'
    for steps in (64, 256):
        for enabled in (False, True):
            name = f'{"hash_all" if enabled else "native"}_{steps}'
            torch.cuda.empty_cache()
            t = hash_experiment.train(updates=4, memory_on=enabled, steps=steps, label=name, saves=[])
            got[name] = {'warm_average_sec': float(np.mean(t[1:])), 'all_seconds': t,
                         'peak_gib': torch.cuda.max_memory_allocated() / 2**30}
            path.write_text(json.dumps(got, indent=2) + '\n')
    add = lambda steps: got[f'hash_all_{steps}']['warm_average_sec'] - got[f'native_{steps}']['warm_average_sec']
    got['projected_added_hours'] = (12500 * add(64) + 3125 * add(256)) / 3600
    got['projected_baseline_hours'] = (12500 * got['native_64']['warm_average_sec'] +
                                      3125 * got['native_256']['warm_average_sec']) / 3600
    path.write_text(json.dumps(got, indent=2) + '\n')
    print(json.dumps(got, indent=2))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'parity':
        parity()
    elif mode == 'cost':
        current_cost()
    elif mode == 'replay':
        checkpoint = T3.OUT / 'model_3000.pt'
        T3.OUT = HERE / 'run'
        probe = SharedPlaceBank()
        T3.evaluate(checkpoint, 'world_write', read_probe=probe)
        report(T3.OUT / 'eval_world_write.npz', probe)
    else:
        raise ValueError(mode)
