"""Read the real trained T3 state at a written donor pose, with and without alignment."""

import json

import numpy as np
import torch

from .audit import T3, HERE, OFFSETS, slot_map


class DonorProbe:
    modes = ('donor_same_slots', 'donor_aligned', 'observed_donor_aligned')

    def __init__(self):
        self.rows = []

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, archive, labels, choices):
        # All source poses are from the actual write history. The oracle picks
        # one donor for the frame, with the same donor and cells in all arms.
        target_idx, source_slots, target_slots, recorded = [], [], [], []
        donor_query = run['pos'].clone()
        lag = mem.window + 1
        for b, t in choices:
            ep, ts = int(run['ep'][b, t]), int(run['ts'][b, t])
            lab = labels[ep]
            cells = np.flatnonzero(lab['kind'][ts] == 2)
            if not len(cells) or lab['exact_at'][ts] >= 0:
                continue
            cuts = np.asarray([i for i in range(ts - lag + 1) if (ep, i) in archive], dtype=np.int64)
            if not len(cuts):
                continue
            pos = lab['pos']
            slots, covers = slot_map(pos[ts] + OFFSETS[cells], pos[cuts])
            distance = np.abs(pos[cuts] - pos[ts]).sum(-1)
            best = int(np.lexsort((-cuts, distance, -covers.sum(-1)))[0])
            donor = int(cuts[best])
            supported = covers[best]
            if not supported.any():
                continue
            self.rows.append({'episode': ep, 'target': ts, 'donor': donor, 'cells': len(cells),
                              'covered': int(supported.sum()), 'distance': int(distance[best])})
            donor_query[b, t] = torch.as_tensor(pos[donor] - pos[0], device=donor_query.device)
            target_idx.append((b, t))
            source_slots.append(torch.as_tensor(slots[best, supported], device=donor_query.device))
            target_slots.append(torch.as_tensor(cells[supported], device=donor_query.device))
            recorded.append(archive[(ep, donor)].to(donor_query.device).float().unflatten(-1, (T3.SLOTS, mem.c)))

        variants = {name: [] for name in self.modes}
        for bank, bk in enumerate(run['bank']):
            native = run['reads_slots'][bank]
            if not target_idx:
                for name in variants:
                    variants[name].append(mem.tokens(native, run['fix']))
                continue
            q = mem.feature(bank, donor_query)
            st = run['state']
            state = {'P': st['P'][:, bank], 'Wd': st['Wd'][:, bank], 'uid': st['uid']}
            raw, _ = mem.solve(bank, bk['keys'], bk['vals'], bk['wts'], bk['wrote'], bk['euid'],
                               run['uid'], run['valid'], state, q, run['valid'], run['js'])
            raw = raw.unflatten(-1, (T3.SLOTS, mem.c))
            unaligned, aligned, read_actual = (native.clone() for _ in self.modes)
            for (b, t), src, dst, val in zip(target_idx, source_slots, target_slots, recorded):
                unaligned[b, t, dst] = raw[b, t, dst]
                aligned[b, t, dst] = raw[b, t, src]
                read_actual[b, t, dst] = val[bank, src]
            for name, v in zip(self.modes, (unaligned, aligned, read_actual)):
                variants[name].append(mem.tokens(v, run['fix']))
        return variants


def report(probe, out):
    with np.load(out) as data:
        with np.load(T3.ROOT / 'artifacts/experiments/20261128_t3_finetune/run/eval_update_3000.npz') as recorded:
            for key in ('ep', 'ts', 'count_archived', 'count_archived_unseen_pose', 'count_new'):
                np.testing.assert_array_equal(recorded[key], data[key])
            parity = {name: float(np.abs(recorded[f'memory/{name}'] - data[f'memory/{name}']).max())
                      for name in ('archived_unseen_pose', 'new', 'full')}
            for name in parity:
                np.testing.assert_allclose(recorded[f'memory/{name}'], data[f'memory/{name}'], atol=0.002, rtol=1e-4)
        ep = data['ep']
        rng = np.random.default_rng(291126)
        draws = rng.integers(1 << 30, size=(6000, len(np.unique(ep))))
        pairs = [(a, 'memory') for a in (*probe.modes, 'oracle')]
        pairs += [('donor_aligned', 'donor_same_slots'), ('donor_aligned', 'observed_donor_aligned')]
        summary = {'native_parity_max_abs': parity, 'served_requests': len(probe.rows),
                   'served_cells': sum(r['covered'] for r in probe.rows),
                   'unwritten_archived_cells': int(data['count_archived_unseen_pose'].sum())}
        for level in ('', 's0_'):
            for a, b in pairs:
                summary[f'{level}{a}_vs_{b}'] = {
                    k: T3.paired(data[f'{a}/{level}{k}'], data[f'{b}/{level}{k}'], ep, draws)
                    for k in ('archived_unseen_pose', 'new', 'full')}
    return summary


if __name__ == '__main__':
    checkpoint = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'run'
    probe = DonorProbe()
    T3.evaluate(checkpoint, 'pose_read', read_probe=probe)
    (T3.OUT / 'donors.json').write_text(json.dumps(probe.rows, indent=2) + '\n')
    summary = report(probe, T3.OUT / 'eval_pose_read.npz')
    (HERE / 'latent_audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
