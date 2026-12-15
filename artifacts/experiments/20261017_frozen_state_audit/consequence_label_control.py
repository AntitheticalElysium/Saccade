"""Read-only label diagnostic: global attack AUC can be root risk, not action ranking.

Uses exact already-opened diagnosis labels only. No frames, encoders, predictors,
simulator, fitting, optimization, or learned readers. The prespecified score is
the number of exact adjacent zombies at the root, repeated across all actions.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import torch

ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / 'artifacts/eda/diagnosis_futures_v1'
SPLIT = ROOT / 'artifacts/eda/spatial_encoder_v1/split_v2.json'
OUT = ROOT / 'artifacts/eda/frozen_state_audit_v1/consequence_labels.json'
ADJ = [22, 30, 32, 40]


def metrics(scores, labels):
    score = torch.tensor(scores, dtype=torch.float64)
    label = torch.tensor(labels, dtype=torch.bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if not npos or not nneg:
        return {'auc': None, 'ap': None, 'positives': npos, 'units': len(label)}
    order = score.argsort(descending=True)
    s, l = score[order], label[order].double()
    end = torch.cat([s[1:] != s[:-1], torch.ones(1, dtype=torch.bool)])
    tp = l.cumsum(0)[end]
    total = torch.arange(1, len(l) + 1, dtype=torch.float64)[end]
    fp = total - tp
    dtp = tp - torch.cat([torch.zeros(1, dtype=torch.float64), tp[:-1]])
    return {
        'auc': float(torch.trapezoid(torch.cat([torch.zeros(1), tp / npos]),
                                     torch.cat([torch.zeros(1), fp / nneg]))),
        'ap': float(((tp / total) * dtp).sum() / npos),
        'positives': npos, 'units': len(label), 'prevalence': npos / len(label),
    }


def fresh():
    return {'roots': 0, 'episodes': set(), 'all_action_units': 0,
            'zero_alive_units': 0, 'one_alive_units': 0, 'two_plus_alive_units': 0,
            'attack_units': 0, 'attack_key_events': 0, 'attack_episodes': set(),
            'fatal_key_outcomes': 0, 'fatal_units': 0, 'fatal_attack_key_outcomes_excluded': 0,
            'scores': [], 'labels': [], 'units': [],
            'variable_label_roots': 0, 'variable_label_episodes': set(),
            'within_root_comparable_pos_neg_pairs': 0, 'within_root_correct_plus_half_tie': 0.,
            'alive_attack_roots': 0}


def main():
    torch.set_num_threads(2)
    split = json.loads(SPLIT.read_text())
    selected = set(split['fit'] + split['test'])
    fit, test = set(split['fit']), set(split['test'])
    output = {name: fresh() for name in ('all_roots', 'registered_split', 'split_fit', 'split_test')}
    ri = 0
    sources = []
    for path in sorted(DIAG.glob('seed-*.pt')):
        rows = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        sources.append({'path': str(path.relative_to(ROOT)), 'roots': len(rows), 'bytes': path.stat().st_size})
        for row in rows:
            seed = int(row['seed'])
            root_mobs = row['root_visible'][1071:1512].reshape(63, 7) > 0
            root_score = int(root_mobs[ADJ, 0].sum())
            dead = row['onestep_dead'].bool()
            alive = ~dead
            alive_count = alive.sum(0)
            h0 = (row['root_visible'][1512].float() * 9).round()
            h1 = (row['onestep_visible'][..., 1512].float() * 9).round()
            dh = h1 - h0
            drop = dh <= -1
            # Match tierb_eval_v2: require at least two alive keys per action.
            valid = alive_count >= 2
            attack = (drop & alive).any(0)
            units = []
            for action in torch.nonzero(valid)[:, 0].tolist():
                units.append({'root': ri, 'seed': seed, 'action': action, 'alive_keys': int(alive_count[action]),
                              'attack': bool(attack[action]), 'mean_dh': float(dh[alive[:, action], action].mean()),
                              'root_adjacent_zombies': root_score, 'root_health': float(h0)})
            positives = sum(unit['attack'] for unit in units)
            negatives = len(units) - positives
            parts = ['all_roots']
            if ri in selected:
                parts += ['registered_split', 'split_fit' if ri in fit else 'split_test']
            for name in parts:
                o = output[name]
                o['roots'] += 1; o['episodes'].add(seed); o['all_action_units'] += 17
                o['zero_alive_units'] += int((alive_count == 0).sum())
                o['one_alive_units'] += int((alive_count == 1).sum())
                o['two_plus_alive_units'] += int(valid.sum())
                o['attack_units'] += positives
                o['attack_key_events'] += int((drop & alive & valid[None]).sum())
                if positives:
                    o['attack_episodes'].add(seed); o['alive_attack_roots'] += 1
                o['fatal_key_outcomes'] += int(dead.sum())
                o['fatal_units'] += int(dead.any(0).sum())
                o['fatal_attack_key_outcomes_excluded'] += int((dead & drop).sum())
                if positives and negatives:
                    o['variable_label_roots'] += 1; o['variable_label_episodes'].add(seed)
                o['within_root_comparable_pos_neg_pairs'] += positives * negatives
                o['within_root_correct_plus_half_tie'] += .5 * positives * negatives
                o['scores'].extend([root_score] * len(units))
                o['labels'].extend([unit['attack'] for unit in units])
                o['units'].extend(units)
            ri += 1
        del rows
    for name, o in output.items():
        o['root_only_global_metrics'] = metrics(o.pop('scores'), o.pop('labels'))
        den = o['within_root_comparable_pos_neg_pairs']
        o['within_root_attack_auc_pair_weighted'] = o.pop('within_root_correct_plus_half_tie') / den if den else None
        o['within_root_attack_auc_root_weighted'] = .5 if o['variable_label_roots'] else None
        for key, value in list(o.items()):
            if isinstance(value, set):
                o[key] = len(value)
    result = {'protocol': __doc__, 'device': 'cpu', 'threads': torch.get_num_threads(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'split_sha256': hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
              'cohort': 'All already-opened diagnosis roots; split figures use existing split_v2.json',
              'no_frames_read': True, 'no_model_or_simulator_calls': True, 'no_fitting': True,
              'target': 'Any alive key loses >=1 shown health; at least2alivekeys; survivor-conditioned as tierb_eval_v2',
              'score': 'Exact root adjacent-zombie count on [22,30,32,40], held constant over17actions',
              'interpretation': 'Global root/action AUC can reflect between-root danger despite zero within-root action ranking. This does not explain measured world performance or establish a decision-useful readout.',
              'input_file_inventory_not_full_content_hashes': sources, 'populations': output}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({name: {key: value for key, value in o.items() if key != 'units'} for name, o in output.items()}, indent=2))


if __name__ == '__main__':
    main()
