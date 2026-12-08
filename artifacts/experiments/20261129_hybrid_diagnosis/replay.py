"""Frozen branch interventions with matched requests and a real-value bank check."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

H = importlib.import_module('artifacts.experiments.20261129_hybrid_finetune.train')
S = importlib.import_module('artifacts.experiments.20261129_fast_place_bank.scheduled')
T3 = H.T3
HERE = Path(__file__).resolve().parent


class Observe:
    def __init__(self):
        calibration = T3.PL.load()['calib'].world.to(T3.DEV)
        self.cells = calibration.nonzero(as_tuple=True)[0]
        self.slot_mask = F.pad(calibration, (0, 1))
        self.rms = []
        self.chunk = 0
        self.n_cells = 0

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        lanes = len(run['uid'])
        self.width, self.channels = mem.width, mem.c
        ok = run['valid'][:, T3.CTX_P:]
        self.n_cells += int(ok.sum()) * len(self.cells)
        if not self.rms:
            self.rms = [[0., 0.] for _ in mem.banks]
        for i, bank in enumerate(mem.banks):
            token = run['reads'][i][lanes][:, T3.CTX_P:, self.cells].float()
            x = bank.out(token) * bank.gate
            self.rms[i][0] += float((token.square().sum((-1, -2)) * ok).sum())
            self.rms[i][1] += float((x.square().sum((-1, -2)) * ok).sum())
        self.chunk += 1

    def amplitudes(self):
        return [
            {'read_rms': (r / (self.channels * self.n_cells)) ** 0.5,
             'residual_rms': (v / (self.width * self.n_cells)) ** 0.5}
            for r, v in self.rms
        ]


class T3Ablations(Observe):
    modes = ('world_slots', 'unit_weights', 'unit_world_slots', 'zero_injection')
    whole_window = modes

    def __init__(self):
        super().__init__()
        self.states = {}

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        super().observe(mem, run)
        micro = run['microbatch']
        first = run['state']
        arrived = self.states.get(micro)
        if arrived is None:
            arrived = {k: first[k] for k in ('P', 'Wd', 'uid')}
        next_states = []
        unit = []
        for i, b in enumerate(run['bank']):
            state = {'P': arrived['P'][:, i], 'Wd': arrived['Wd'][:, i], 'uid': arrived['uid']}
            value, after = mem.solve(i, b['keys'], b['vals'], torch.ones_like(b['wts']),
                                      b['wrote'], b['euid'], run['uid'], run['valid'], state,
                                      b['q'], run['rvalid'], run['js'])
            unit.append(value.unflatten(-1, (T3.SLOTS, mem.c)))
            next_states.append(after)
        self.states[micro] = {k: torch.stack([s[k] for s in next_states], 1) for k in ('P', 'Wd')}
        self.states[micro]['uid'] = next_states[0]['uid']
        run['unit_slots'] = unit

    def __call__(self, mem, run, _archive, _labels, _choices):
        mask = self.slot_mask[:, None]
        fix = run['fix']
        return {
            'world_slots': [mem.tokens(x * mask, fix) for x in run['reads_slots']],
            'unit_weights': [mem.tokens(x, fix) for x in run['unit_slots']],
            'unit_world_slots': [mem.tokens(x * mask, fix) for x in run['unit_slots']],
            'zero_injection': [torch.zeros_like(r[len(fix)]) for r in run['reads']],
        }


class HybridAblations(Observe):
    modes = ('half', 'double', 'same_pose_values')
    whole_window = ('half', 'double')

    def __init__(self):
        super().__init__()
        self.parity = []
        self.exact_cells = 0

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        super().observe(mem, run)
        if self.chunk not in (1, 8, 16, 23):
            return
        state = run['state']
        p, lanes = T3.CTX_P, len(run['uid'])
        pos = run['pos'][:, p:]
        donor = torch.cat((state['pend_pos'], pos), 1)[:, :pos.shape[1]]
        poses, remap = torch.unique(torch.cat((donor, pos), 1).flatten(0, 1), dim=0, return_inverse=True)
        ids, strengths = mem.place.code(poses)
        write, read = remap.reshape(lanes, -1).split(pos.shape[1], 1)
        values = torch.cat([b['payload'] for b in run['bank']], -1)
        independent = {'P': state['P'].clone(), 'uid': state['uid'].clone(),
                       'W': state['W'].transpose(1, 2).flatten(2).contiguous()}
        ref = S.ScheduledWrites(mem.place, lanes, values.shape[-1], state=independent)
        ref.mapping.copy_(state['mapping'])
        ref.n_features.copy_(state['n_features'])
        recalled, resets = ref.run_chunk(donor, ids, strengths, write, read, values, run['wrote'],
                                         run['uid'][:, p:], run['valid'][:, p:])
        ref.commit((ref.count > 0).nonzero(as_tuple=True)[0], factors=ref.cached)
        ref.validate()
        expected = torch.cat([r[lanes][:, p:, self.cells] for r in run['reads']], -1)
        next_state = run['new_state']

        def relative(a, b):
            return float((a - b).norm() / b.norm().clamp_min(1e-10))

        assert torch.equal(ref.mapping, next_state['mapping'])
        row = {'chunk': self.chunk, 'resets': resets,
               'read_relative': relative(recalled, expected),
               'carry_relative': relative(ref.w, next_state['W'].transpose(1, 2).flatten(2)),
               'covariance_relative': relative(ref.p, next_state['P'])}
        self.parity.append(row)
        print('real-value recurrence check', row, flush=True)

    def __call__(self, mem, run, archive, labels, choices):
        fix = run['fix']
        slot = [x.clone() for x in run['reads_slots']]
        for b, t in choices:
            ep, ts = int(run['ep'][b, t]), int(run['ts'][b, t])
            lab = labels[ep]
            earlier = int(lab['exact_at'][ts])
            if earlier < 0 or (ep, earlier) not in archive:
                continue
            seen = set(np.flatnonzero(lab['kind'][ts] == 2))
            which = self.cells[[int(x) in seen for x in self.cells.tolist()]]
            if not len(which):
                continue
            observed = archive[(ep, earlier)].to(fix.device).float().unflatten(-1, (T3.SLOTS, mem.c))
            for i in range(len(slot)):
                slot[i][b, t, which] = observed[i, which]
            self.exact_cells += len(which)
        return {'half': [mem.tokens(x * .5, fix) for x in run['reads_slots']],
                'double': [mem.tokens(x * 2, fix) for x in run['reads_slots']],
                'same_pose_values': [mem.tokens(x, fix) for x in slot]}


def report(kind, probe):
    target = T3.OUT / f'eval_{kind}.npz'
    original = (H.HERE if kind == 'hybrid' else T3.HERE) / 'run' / 'eval_update_2000.npz'
    with np.load(target) as a, np.load(original) as b:
        for k in ('ep', 'ts', 'count_archived_unseen_pose', 'count_archived_exact_pose', 'count_new'):
            np.testing.assert_array_equal(a[k], b[k])
        ep = a['ep']
        draws = np.random.default_rng(291129).integers(1 << 30, size=(6000, len(np.unique(ep))))
        kinds = ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose', 'archived_changed_written',
                 'previous_still', 'previous_moved', 'recent_return', 'new', 'hud', 'glimpse', 'lighting',
                 's0_archived_exact_pose', 's0_archived_unseen_pose')
        pairs = [(mode, 'memory') for mode in probe.modes]
        if kind == 'hybrid':
            pairs.extend([('same_pose_values', 'oracle'), ('double', 'empty'), ('half', 'empty')])
        else:
            pairs.append(('empty', 'zero_injection'))
        stats = {f'{x}_vs_{y}': {k: T3.paired(a[f'{x}/{k}'], a[f'{y}/{k}'], ep, draws) for k in kinds}
                 for x, y in pairs}
        stats['rerun_native_full_change_pct'] = T3.paired(a['memory/full'], b['memory/full'], ep, draws)
        stats['residuals'] = probe.amplitudes()
        if kind == 'hybrid':
            stats.update(recurrence_parity=probe.parity, same_pose_cells=probe.exact_cells)
        stats['panel'] = {'episodes': len(np.unique(ep)), 'requests': len(ep)}
    output = HERE / f'{kind}_diagnosis.json'
    output.write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    kind = sys.argv[1]
    checkpoint = (H.HERE if kind == 'hybrid' else T3.HERE) / 'run/model_2000.pt'
    T3.OUT = HERE / 'run'
    assert kind in ('hybrid', 't3')
    probe = HybridAblations() if kind == 'hybrid' else T3Ablations()
    T3.evaluate(checkpoint, kind, read_probe=probe, install_fn=H.install if kind == 'hybrid' else T3.install)
    report(kind, probe)
