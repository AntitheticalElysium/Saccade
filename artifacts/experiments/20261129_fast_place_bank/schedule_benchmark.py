"""Compare per-frame host synchronization with one geometry plan per chunk."""

import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from .experiment import FastBank, HERE, T3, S, real_pose_fixture, save
from .grouped import GroupedWrites
from .scheduled import ScheduledWrites


@torch.no_grad()
def measure():
    torch.set_float32_matmul_precision('highest')
    place = S.SharedPlaceBank().make_place(SimpleNamespace(width=256))
    lanes, frames = 16, 512
    keys, strengths, read = real_pose_fixture(place, lanes, frames)
    write = read.roll(5, 1)
    pos = torch.stack((write, torch.zeros_like(write)), -1)
    t = torch.arange(frames, device=T3.DEV)[None]
    lane = torch.arange(lanes, device=T3.DEV)[:, None]
    reset_at = 100 + 11 * lane
    second = t >= reset_at
    uid = lane + second.long() * lanes
    valid = torch.ones_like(uid, dtype=torch.bool)
    valid[-2, :3] = False
    valid[-1, -9:] = False
    wrote = (t >= 5) & (~second | (t >= reset_at + 5)) & valid
    wrote[-2, :8] = False
    gen = torch.Generator(device=T3.DEV).manual_seed(291128)
    y = torch.randn(lanes, frames, place.nW, 128, device=T3.DEV, generator=gen)

    def one_pass(mode, steps, check=False):
        state = ScheduledWrites(place, lanes, 128) if mode == 'scheduled' else GroupedWrites(place, lanes, 128, compact=True)
        outputs = []
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for lo in range(0, frames, steps):
            s = slice(lo, lo + steps)
            if mode == 'scheduled':
                out, _ = state.run_chunk(pos[:, s], keys, strengths, write[:, s], read[:, s], y[:, s],
                                         wrote[:, s], uid[:, s], valid[:, s])
            else:
                out = []
                for j in range(s.start, s.stop):
                    state.reset(valid[:, j], uid[:, j])
                    k, q = write[:, j], read[:, j]
                    state.write(pos[:, j], keys[k], strengths[k], y[:, j], wrote[:, j])
                    out.append(state.read(keys[q], strengths[q]) * valid[:, j, None, None])
                out = torch.stack(out, 1)
            if check:
                outputs.append(out.cpu())
        state.commit(torch.arange(lanes, device=T3.DEV))
        if mode == 'scheduled':
            state.validate()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        if check:
            return (torch.cat(outputs, 1), state.w.cpu(), state.p.cpu(), state.mapping.cpu()), elapsed
        return elapsed

    summary = {}
    for steps in (64, 256):
        reference, _ = one_pass('active', steps, check=True)
        changed, _ = one_pass('scheduled', steps, check=True)
        assert torch.equal(reference[-1], changed[-1])
        errors = {arg: float((a - b).norm() / a.norm().clamp_min(1e-10))
                  for arg, a, b in zip(('reads', 'values', 'covariance'), reference[:3], changed[:3])}
        assert max(errors.values()) < 1e-5, errors
        del reference, changed
        all_times = {'active': [], 'scheduled': []}
        for order in (('active', 'scheduled'), ('scheduled', 'active'), ('active', 'scheduled')):
            for mode in order:
                all_times[mode].append(one_pass(mode, steps))
        median = {k: float(np.median(v)) / (lanes * frames) * 1000 for k, v in all_times.items()}
        summary[str(steps)] = {'relative_errors': errors, 'ms_per_stream_frame': median, 'wall_s': all_times,
                               'speedup': median['active'] / median['scheduled']}
        save('schedule_timing', summary)


class PairedBanks:
    modes = ('compact_bank', 'scheduled_bank')

    def __init__(self):
        self.compact = FastBank('active')
        self.scheduled = FastBank('scheduled')
        self.equal_chunks = 0
        self.calls = 0
        self.max_abs = 0.0
        self.error, self.mass = 0.0, 0.0

    def observe(self, mem, run):
        engines = (self.compact, self.scheduled)
        if self.calls % 2:
            engines = engines[::-1]
        banks = {}
        for engine in engines:
            engine.observe(mem, run)
            banks[engine.backend] = run['world_values']
        old, new = banks['active'], banks['scheduled']
        self.equal_chunks += torch.equal(old, new)
        diff = new - old
        self.max_abs = max(self.max_abs, float(diff.abs().max()))
        self.error += float(diff.square().sum())
        self.mass += float(old.square().sum())
        run['paired_bank_values'] = banks
        self.calls += 1

    def __call__(self, mem, run, archive, labels, choices):
        output = {}
        for label, engine in zip(self.modes, (self.compact, self.scheduled)):
            run['world_values'] = run['paired_bank_values'][engine.backend]
            output[label] = engine(mem, run, archive, labels, choices)['world_write']
        return output


def replay():
    checkpoint = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'run'
    paired = PairedBanks()
    T3.evaluate(checkpoint, 'schedule_pair', read_probe=paired)
    with np.load(T3.OUT / 'eval_schedule_pair.npz') as rows:
        effects = {tail: 100 * float((rows[f'scheduled_bank/{tail}'] - rows[f'compact_bank/{tail}']).sum()) /
                         max(float(rows[f'compact_bank/{tail}'].sum()), 1e-10)
                   for key in rows if key.startswith('compact_bank/')
                   for tail in [key.removeprefix('compact_bank/')]}
        equal_loss = all(np.array_equal(rows['compact_bank/' + k], rows['scheduled_bank/' + k]) for k in effects)
    speeds = {}
    for engine in (paired.compact, paired.scheduled):
        warm = engine.timings[2:]
        speeds[engine.backend] = 1000 * sum(x['seconds'] for x in warm) / sum(x['lanes'] * x['steps'] for x in warm)
    assert paired.compact.resets == paired.scheduled.resets
    save('replay_scheduled', {'ms_per_stream_frame': speeds, 'frames': paired.scheduled.nt,
                              'resets': paired.scheduled.resets, 'chunks': paired.calls,
                              'bit_equal_read_chunks': paired.equal_chunks, 'max_read_abs': paired.max_abs,
                              'relative_read_error': (paired.error / max(paired.mass, 1e-10)) ** 0.5,
                              'loss_bit_equal': equal_loss, 'loss_difference_pp': effects,
                              'strict_parity_passed': max(abs(x) for x in effects.values()) < 0.1})


if __name__ == '__main__':
    if sys.argv[1:] == ['replay']:
        replay()
    else:
        measure()
