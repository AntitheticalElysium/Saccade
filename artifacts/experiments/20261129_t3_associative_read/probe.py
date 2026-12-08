"""Causal cell-wise addressing of a frozen World-T3 bank, from learned phase codes."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
A = importlib.import_module('artifacts.experiments.20261129_t3_pose_read.audit')
HERE = Path(__file__).resolve().parent
NATIVE_PANEL = T3.OUT / 'eval_update_3000.npz'
FIT = HERE / 'null_fit.json'


def cell_keys(phase, offsets):
    location = phase[..., None, :] + offsets
    return torch.cat((location.cos(), location.sin()), -1)


def addresses(phase, past, offsets):
    """One best source view and slot per query, using the trained Code.sim."""
    if not len(past):
        raise ValueError('expected a nonempty causal bank history')
    keys, inverse = torch.unique(past, return_inverse=True, dim=0)
    first = torch.full((len(keys),), len(past), device=past.device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(past), device=past.device), reduce='amin')
    query = cell_keys(phase, offsets)
    candidates = cell_keys(keys, offsets).flatten(0, 1)
    affinity = query @ candidates.T / phase.numel()
    score, index = affinity.max(-1)
    return score, first[index // len(offsets)], index % len(offsets)


@torch.no_grad()
def fit_null():
    """Unsupervised score calibration on a fixed TRAIN sample, with no place labels."""
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    train = T3.D.load_split(saved['cfg'])['train']
    sample = np.random.default_rng(291126).choice(len(train), 64, replace=False)
    parts = T3.PL.load()
    code = parts['code']
    offsets = code.psi[parts['calib'].world.to(T3.DEV)]
    lag = T3.CFG['memory']['window'] + 1
    with np.load(T3.W.S.LABELS / 's0_train_labels.npz') as corpus:
        ids = {(int(sh), int(sl)): i for i, (sh, sl) in enumerate(zip(corpus['ep_shard'], corpus['ep_slot']))}
        starts = np.r_[0, np.cumsum(corpus['ep_T'] + 1)]
        all_positions = corpus['s_pos']
    scores = []
    for i in sample:
        ep = train[i]
        j = ids[ep.shard, ep.slot]
        pos = torch.as_tensor(all_positions[starts[j]:starts[j + 1]], device=T3.DEV).float()
        motion = torch.diff(pos, dim=0, prepend=pos[:1])
        phase = code.step(motion.cumsum(0))
        for t in range(lag, len(phase), 16):
            score, _, _ = addresses(phase[t], phase[:t - lag + 1], offsets)
            scores.append(score.cpu())
    x = torch.cat(scores).double()
    centers = torch.stack((x.min(), x.max()))
    for _ in range(50):
        left = x < centers.mean()
        update = torch.stack((x[left].mean(), x[~left].mean()))
        if torch.equal(centers, update):
            break
        centers = update
    result = {'episodes': len(sample), 'scores': len(x), 'means': centers.tolist(),
              'cluster_counts': [int(left.sum()), int((~left).sum())],
              'null_score': float(centers.mean())}
    FIT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def read_matching_slots(mem, bank, state, lane, time, query_phase, output_slots):
    """Evaluate just the selected value rows at donor keys, using the existing bank state."""
    q = mem.phase_feature(bank, query_phase)
    values = []
    for b, t, key, slots in zip(lane.split(192), time.split(192), q.split(192), output_slots.split(192)):
        cols = (slots[..., None] * mem.c + torch.arange(mem.c, device=q.device)).flatten(1)
        base = torch.where(state['use_carry'][b, t, None, None],
                           state['carried'][b[:, None], cols], state['base'][cols])
        base_read = torch.bmm(base, key[..., None]).squeeze(-1)
        blend = torch.bmm(key[:, None], state['up'][b]).squeeze(1) * state['visible'][b, t]
        residual = state['residual'].transpose(1, 2)[b[:, None], cols]
        read = base_read + torch.bmm(residual, blend[..., None]).squeeze(-1)
        values.append(read.reshape(len(b), slots.shape[1], mem.c))
    return torch.cat(values)


class AssociativeProbe:
    modes = ('associative', 'same_slot', 'local_competition')
    capture_read_factors = True

    def __init__(self, code, world, null, local_reach):
        self.offsets = code.psi[world]
        self.cells = torch.nonzero(world, as_tuple=True)[0]
        self.world_cells = self.cells.cpu().numpy()
        self.null = null
        self.local_reach = local_reach
        self.history = {}
        self.rows = []
        self.parity = []

    @torch.autocast('cuda', enabled=False)
    def observe(self, mem, run):
        # T3's input is already the integrated displacement from its motion
        # sensor. Keep only its phase, with occurrence-local time and identity.
        theta = run['pos'].float() @ mem.code.T
        uid, ok = run['uid'].cpu().numpy(), run['valid'].cpu().numpy()
        p = T3.CTX_P
        # The evaluator calls this separately for each microbatch of lanes.
        # Replace the histories of only the occurrences in this call.
        touched = set(uid[ok].tolist())
        active = {ident: past for ident, past in self.history.items() if ident not in touched}
        occurrence_at = {}
        chunk_history = {}
        for lane in range(len(uid)):
            new = np.flatnonzero(ok[lane, p:]) + p
            for ident in np.unique(uid[lane, new]):
                group = new[uid[lane, new] == ident]
                old = self.history.get(int(ident), theta.new_empty((0, theta.shape[-1])))
                combined = torch.cat((old, theta[lane, group.tolist()]))
                ident = int(ident)
                chunk_history[ident] = combined
                occurrence_at.update({(lane, int(t)): (ident, len(old) + j) for j, t in enumerate(group)})
                if group[-1] == new[-1]:
                    active[ident] = combined
        run['phase_history'] = chunk_history
        run['phase_occurrence'] = occurrence_at
        self.history = active

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, _archive, _labels, choices):
        # A target can see only its own earlier observations. The scorer's
        # archive and simulator geometry are deliberately unused here.
        lane, time, source, target, query, local = [], [], [], [], [], []
        for b, t in choices:
            ident, index = run['phase_occurrence'][b, t]
            if index != run['ts'][b, t]:
                raise AssertionError('causal phase history is incomplete for this occurrence')
            frames = run['phase_history'][ident]
            end = index - mem.window
            if end <= 0:
                continue
            score, donor, slot = addresses(frames[index], frames[:end], self.offsets)
            accepted = score > self.null
            recent = frames[max(0, index - self.local_reach):index]
            recent_score, _, _ = addresses(frames[index], recent, self.offsets)
            wins = accepted & (score > recent_score)
            donor_t = donor[accepted]
            n = len(donor_t)
            self.rows.append(dict(episode=int(run['ep'][b, t]), frame=int(run['ts'][b, t]), occurrence=index,
                                  slots=self.cells[accepted].tolist(), src_slots=self.cells[slot[accepted]].tolist(),
                                  source_times=donor_t.tolist(), local_won=(~wins[accepted]).tolist()))
            if n == 0:
                continue
            lane.append(torch.full((n,), b, dtype=torch.long, device=donor_t.device))
            time.append(torch.full_like(lane[-1], t))
            source.append(self.cells[slot[accepted]])
            target.append(self.cells[accepted])
            query.append(frames[donor_t])
            local.append(wins[accepted])

        variants = {name: [] for name in self.modes}
        if not lane:
            for r in run['reads_slots']:
                for name in self.modes:
                    variants[name].append(mem.tokens(r, run['fix']))
            return variants
        b, t, source, target, query, local = map(torch.cat, (lane, time, source, target, query, local))
        output_slots = torch.stack((source, target), -1)
        for bank, bk in enumerate(run['bank']):
            native = run['reads_slots'][bank]
            state = bk['read_factors']
            value = read_matching_slots(mem, bank, state, b, t, query, output_slots)
            q0 = run['pos'][b[:16], t[:16]].float() @ mem.code.T
            check = read_matching_slots(mem, bank, state, b[:16], t[:16], q0, target[:16, None])
            self.parity.append(float((check[:, 0] - native[b[:16], t[:16], target[:16]]).abs().max()))
            aligned, same, competed = (native.clone() for _ in self.modes)
            aligned[b, t, target] = value[:, 0]
            same[b, t, target] = value[:, 1]
            competed[b[local], t[local], target[local]] = value[local, 0]
            for name, slots in zip(self.modes, (aligned, same, competed)):
                variants[name].append(mem.tokens(slots, run['fix']))
        return variants


def report(probe, out):
    # The route and intervention have finished. Geometry can now score their choices.
    metadata, labels, _, _ = A.load_panel(3000, rows_path=NATIVE_PANEL)
    geometry = {}
    for mode in ('associative', 'local_competition'):
        stats = {name: [0, 0, 0] for name in ('all', 'archived_exact', 'archived_unwritten', 'new', 'new_in_map')}
        lookup = {(r['episode'], r['frame']): r for r in probe.rows}
        donors, unwritten_donors = [], []
        for ep, t in zip(metadata['ep'], metadata['ts']):
            lab = labels[ep]
            row = lookup.get((ep, t))
            archived = lab['kind'][t] == 2
            tag = 'archived_exact' if lab['exact_at'][t] >= 0 else 'archived_unwritten'
            new = lab['kind'][t] == 3
            xy = lab['pos'][t] + A.OFFSETS
            in_map = ((xy >= 0) & (xy < 64)).all(-1)
            masks = {'all': np.isin(np.arange(T3.MAP), probe.world_cells), tag: archived, 'new': new,
                     'new_in_map': new & in_map}
            for name, mask in masks.items():
                stats[name][0] += int(mask.sum())
            if row is None or not row['source_times']:
                continue
            assert row['occurrence'] == t
            dst, src, times = (np.asarray(row[name], np.int64) for name in ('slots', 'src_slots', 'source_times'))
            assert (times <= t - (T3.CFG['memory']['window'] + 1)).all()
            if mode == 'local_competition':
                keep = ~np.asarray(row['local_won'])
                dst, src, times = dst[keep], src[keep], times[keep]
            equivalent = (lab['pos'][t] + A.OFFSETS[dst] == lab['pos'][times] + A.OFFSETS[src]).all(-1)
            donors.append(len(np.unique(lab['pos'][times], axis=0)))
            if tag == 'archived_unwritten' and archived.any():
                unwritten_donors.append(donors[-1])
            for name, mask in masks.items():
                stats[name][1] += int(mask[dst].sum())
                stats[name][2] += int((mask[dst] & equivalent).sum())
        geometry[mode] = {'counts_eligible_selected_correct': stats,
                          'donors_median_p90': np.quantile(donors, [0.5, 0.9]).tolist(),
                          'unwritten_donors_median_p90': np.quantile(unwritten_donors, [0.5, 0.9]).tolist()}

    with np.load(out) as a, np.load(NATIVE_PANEL) as ref:
        assert all(np.array_equal(ref[k], a[k]) for k in ref.files)
        ep = a['ep']
        draws = np.random.default_rng(291126).integers(1 << 30, size=(6000, len(np.unique(ep))))
        results = {'geometry': geometry, 'native_parity': True}
        if probe.parity:
            results['sparse_read_max_abs'] = max(probe.parity)
            assert results['sparse_read_max_abs'] < 0.002
        for mode in (*probe.modes, 'memory'):
            for other in ('memory', 'empty'):
                if mode == other:
                    continue
                results[f'{mode}_vs_{other}'] = {
                    k: T3.paired(a[f'{mode}/{k}'], a[f'{other}/{k}'], ep, draws)
                    for k in ('archived_exact_pose', 'archived_unseen_pose', 's0_archived_unseen_pose',
                              'new', 'previous_still', 'previous_moved', 'recent_return', 'full')}
        results['aligned_vs_same_slot'] = T3.paired(a['associative/archived_unseen_pose'],
                                                  a['same_slot/archived_unseen_pose'], ep, draws)
        relevant_eps = np.unique(ep[a['count_archived_unseen_pose'] > 0])
        results['unwritten_episodes'] = len(relevant_eps)
        for mode in ('associative', 'local_competition'):
            diff = a[f'{mode}/archived_unseen_pose'] - a['memory/archived_unseen_pose']
            results[f'{mode}_improved_episodes'] = sum(bool(diff[ep == e].sum() < 0) for e in relevant_eps)
    return results


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        fit_null()
    else:
        checkpoint = T3.OUT / 'model_3000.pt'
        T3.OUT = HERE / 'run'
        parts = T3.PL.load()
        calibrated = parts['calib'].world.to(T3.DEV)
        null = json.loads(FIT.read_text())['null_score']
        probe = AssociativeProbe(parts['code'], calibrated, null, T3.CFG['eval']['reach'])
        route_file = T3.OUT / 'routing.json'
        parity_file = T3.OUT / 'sparse_parity.json'
        if sys.argv[1:] == ['report']:
            probe.rows = json.loads(route_file.read_text())
            if parity_file.exists():
                probe.parity = json.loads(parity_file.read_text())
        else:
            T3.evaluate(checkpoint, 'associative', read_probe=probe)
            route_file.write_text(json.dumps(probe.rows) + '\n')
            parity_file.write_text(json.dumps(probe.parity) + '\n')
        result = report(probe, T3.OUT / 'eval_associative.npz')
        (HERE / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
