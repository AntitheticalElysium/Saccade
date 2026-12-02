"""Time and verify the all-write backend, then rerun the real frozen-value panel."""

import argparse
import importlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .update import change_covariance, make_writer
from . import grouped, scheduled


S = importlib.import_module('artifacts.experiments.20261129_shared_place_bank.probe')
T3 = S.T3
HERE = Path(__file__).resolve().parent
REFERENCE = S.HERE / 'run/eval_world_write.npz'


def save(name, payload):
    (HERE / f'{name}.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(name, json.dumps(payload), flush=True)


@torch.no_grad()
def smoke():
    g = torch.Generator(device=T3.DEV).manual_seed(2911)
    u = torch.randn(2, 96, 62, device=T3.DEV, dtype=torch.float64, generator=g)
    u /= torch.exp(torch.linspace(0, 8, 96, device=T3.DEV))[None, :, None]
    p = torch.eye(96, device=T3.DEV, dtype=torch.float64).expand(2, -1, -1).contiguous() * 1000
    exact = p - u @ u.mT
    errs = {}
    for mode in ('tensor32', 'split4', 'split5'):
        actual = p.clone()
        change_covariance(actual, u, mode)
        assert torch.equal(actual, actual.mT)
        errs[mode] = float((actual - exact).norm() / (p - exact).norm())
    assert errs['split5'] < 1e-9, errs
    save('kernel_smoke', errs)


def real_pose_fixture(place, lanes, frames):
    with np.load(T3.W.S.LABELS / 's0_dev_labels.npz') as file:
        positions, lens = file['s_pos'], file['ep_T'] + 1
    start = np.r_[0, np.cumsum(lens)]
    ids = np.argsort(lens)[-lanes:]
    assert lens[ids].min() >= frames
    rel = [positions[start[i]:start[i] + frames] - positions[start[i]] for i in ids]
    pos = torch.as_tensor(np.stack(rel), device=T3.DEV)
    unique, inv = torch.unique(pos.flatten(0, 1), dim=0, return_inverse=True)
    packed = [place.code(q) for q in unique.split(64)]
    support = max(h.shape[-1] for h, _ in packed)
    keys, vals = [torch.cat([F.pad(q, (0, support - q.shape[-1])) for q in group]) for group in zip(*packed)]
    return keys, vals, inv.reshape(lanes, frames)


@torch.no_grad()
def time_trace(place, fixture, mode, frames, print_every, payload=None, read_only_result=False):
    keys, strengths, at = fixture
    lanes = len(at)
    device = keys.device
    nw = place.nW
    run = grouped.GroupedWrites(place, lanes, 128, compact=mode == 'active') if mode in ('grouped', 'active') else None
    state = place.empty(lanes, 128) if run is None else run.state
    p, w = state['P'], state['W']
    writer = place.write if mode == 'reference' else make_writer(mode)
    top = torch.arange(nw, device=device)[None].expand(lanes, -1)
    active = torch.ones(lanes, dtype=torch.bool, device=device)
    poses = torch.stack((at, at.new_zeros(at.shape)), -1)
    g = torch.Generator(device=device).manual_seed(291126)
    snapshots = []
    timing_start = 8
    time_start = time.perf_counter()
    for t in range(frames):
        if t == timing_start:
            torch.cuda.synchronize()
            time_start = time.perf_counter()
        idx, val = keys[at[:, t]], strengths[at[:, t]]
        read = place.recall(w, idx, val) if run is None else run.read(idx, val)
        observed = torch.randn(lanes, nw, 128, device=device, generator=g) if payload is None else payload[t]
        if run is None:
            writer(w, p, idx, val, observed, read, top, active)
        else:
            run.write(poses[:, t], idx, val, observed, active)
        if t % 32 == 0 or t == frames - 1:
            snapshots.append(read.cpu())
        if print_every and (t + 1) % print_every == 0:
            print(mode, lanes, frames, t + 1, flush=True)
    if run is not None:
        run.commit(active.nonzero(as_tuple=True)[0])
    torch.cuda.synchronize()
    per = (time.perf_counter() - time_start) / ((frames - timing_start) * lanes)
    if read_only_result:
        return torch.stack(snapshots), per
    carried_w, carried_p = (w.cpu(), p.cpu()) if run is None else run.original_order()
    return (torch.stack(snapshots), carried_w, carried_p), per


def traces(modes, frames, lanes):
    torch.set_float32_matmul_precision('highest')
    place = S.SharedPlaceBank().make_place(SimpleNamespace(width=256))
    fixture = real_pose_fixture(place, lanes, frames)
    baseline = None
    results = {}
    for mode in modes:
        try:
            got, per = time_trace(place, fixture, mode, frames, 400 if frames > 512 else 0)
        except FloatingPointError as error:
            results[mode] = {'failure': str(error)}
            print(mode, str(error), flush=True)
            continue
        row = {'ms_per_stream_frame': 1000 * per, 'hours_at_P1_volume': per * 25_600_000 / 3600}
        if baseline is None:
            assert mode == 'reference'
            baseline = got
        else:
            for name, a, b in zip(('reads', 'carried_values', 'covariance'), got, baseline):
                row[f'{name}_relative_error'] = float((a - b).norm() / b.norm().clamp_min(1e-10))
        results[mode] = row
        save(f'trace_{lanes}x{frames}', results)
        if got is not baseline:
            del got
        torch.cuda.empty_cache()


def packing():
    torch.set_float32_matmul_precision('highest')
    place = S.SharedPlaceBank().make_place(SimpleNamespace(width=256))
    frames = 256
    keys, strengths, at = real_pose_fixture(place, 16, frames)
    gen = torch.Generator(device=T3.DEV).manual_seed(291126)
    values = torch.randn(frames, len(at), place.nW, 128, device=T3.DEV, generator=gen)

    def pass_at(lanes):
        reads, times = [], []
        for start in range(0, len(at), lanes):
            cut = slice(start, start + lanes)
            pair = keys, strengths, at[cut]
            out, t = time_trace(place, pair, 'active', frames, 0, values[:, cut], read_only_result=True)
            reads.append(out)
            times.append(t)
        return torch.cat(reads, 1), float(np.mean(times))

    baseline = None
    results = {}
    for lanes in (2, 8, 16):
        pass_at(lanes)
        out, per = pass_at(lanes)
        if baseline is None:
            baseline = out
        err = float((out - baseline).norm() / baseline.norm())
        results[str(lanes)] = {'ms_per_stream_frame': per * 1000,
                               'hours_at_P1_volume': per * 25_600_000 / 3600,
                               'read_relative_error': err}
        assert err < .001, results
        save('packing', results)
        torch.cuda.empty_cache()


class FastBank(S.SharedPlaceBank):
    api = T3
    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def make_place(self, mem):
        place = super().make_place(mem)
        if self.backend not in ('grouped', 'active', 'scheduled'):
            place.write = make_writer(self.backend)
        return place

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        if self.backend == 'scheduled':
            scheduled.observe(self, mem, run)
        elif self.backend in ('grouped', 'active'):
            grouped.observe(self, mem, run)
        else:
            super().observe(mem, run)


def replay(mode):
    checkpoint = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'run'
    probe = FastBank(mode)
    T3.evaluate(checkpoint, mode, read_probe=probe)
    target = T3.OUT / f'eval_{mode}.npz'
    with np.load(target) as a, np.load(REFERENCE) as ref:
        ordinary = [k for k in ref.files if not k.startswith('world_write/')]
        assert all(np.array_equal(a[k], ref[k]) for k in ordinary)
        effects = {}
        for k in ref.files:
            if not k.startswith('world_write/'):
                continue
            reference = ref[k]
            effects[k] = {
                'difference_pp_of_native': float(100 * (a[k] - reference).sum() / ref[k.replace('world_write/', 'memory/')].sum()),
                'max_abs_per_request': float(np.abs(a[k] - reference).max())}
        worst = max(abs(x['difference_pp_of_native']) for x in effects.values())
    elapsed = sum(row['seconds'] for row in probe.timings[2:])
    frames = sum(row['lanes'] * row['steps'] for row in probe.timings[2:])
    per = elapsed / frames
    save(f'replay_{mode}', {'max_groupwise_difference_pp': worst, 'strict_parity_passed': worst < 0.1,
                            'normal_arrays_bit_identical': True,
                            'frames': probe.nt, 'ms_per_stream_frame': 1000 * per,
                            'hours_at_P1_volume': per * 25_600_000 / 3600, 'differences': effects})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', choices=('smoke', 'trace', 'replay', 'packing'))
    parser.add_argument('--modes', nargs='+', default=['reference', 'fused64', 'tensor32', 'split5'])
    parser.add_argument('--lanes', type=int, default=8)
    parser.add_argument('--frames', type=int, default=1800)
    args = parser.parse_args()
    if args.run == 'smoke':
        smoke()
    elif args.run == 'trace':
        traces(args.modes, args.frames, args.lanes)
    elif args.run == 'packing':
        packing()
    else:
        replay(args.modes[0])
