"""Extract saved historical learning curves only; no model calls, fitting, or training."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/eda/encoder_recipe_audit_v1/learning_curves.json'
sources = {}


def read(path):
    path = ROOT / path
    b = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(b).hexdigest()
    return json.loads(b)


def main():
    transport = 'artifacts/eda/oracle_v1/transport'
    result = {'scope': __doc__, 'ic_pi_motion': [], 'ic_pi_contracts': {},
              'note': 'IC and PI independently initialize from paired_u0000, a pretrained D parent; their update counts are incremental, not from scratch.'}
    for family in ('ic', 'pi'):
        for seed in (1, 2):
            result['ic_pi_contracts'][f'{family}_s{seed}'] = read(f'{transport}/{family}_seed{seed}/contract.json')
            for update in (500, 1500, 3000):
                path = f'{transport}/{family}_seed{seed}/eval_u{update:04d}/analysis.json'
                a = read(path)['arms'][family]
                row = {'family': family, 'seed': seed, 'incremental_update': update, 'source': path,
                       'static_corruption': a['scored_static_corruption']}
                for reader in ('real', 'bank'):
                    row[reader] = {key: a[reader][key] for key in
                                   ('valid', 'duplicate', 'absent', 'valid_move', 'cow_valid_move', 'dependence', 'scored_joint_ES')}
                result['ic_pi_motion'].append(row)
    result['pi_final_recursive'] = read(transport + '/pi_verdict.json')
    result['ic_final'] = read(transport + '/ic_verdict.json')
    result['ic_3k_to_4p5k_negative'] = read(transport + '/sf_verdict.json')
    result['stage1_M6_L1_DS1_D'] = read('artifacts/eda/health_chain_v1/pd_summary.json')
    evidence = read('artifacts/eda/health_chain_v1/evidence_main.json')
    result['health_natural_loss_length_control'] = {
        key: value for key, value in evidence.items()
        if key == 'positive_control_true_token63_history' or key.startswith('corrt_raw_teacher_')}
    result['scratch_D_teacher_consequence_logs'] = []
    pattern = re.compile(r'gen L1 hit ([\d.]+) beats copy ([\d.]+) \| gen w hit ([\d.]+).*emitted hits (\d+) fresh (\d+) false (\d+)')
    for update in (6000, 12000, 18000, 24000, 30000):
        entry = {'update': update, 'training_seed': 7,
                 'scope': 'Historical teacher-forced health panel and fitted readouts, not within-root action choice or a current future-location gate.'}
        for prefix in ('inflight_scratch_d_at', 'hci_scratch_d_at'):
            path = ROOT / 'artifacts/eda/levers_logs' / f'{prefix}{update}.log'
            raw = path.read_bytes()
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            if prefix.startswith('inflight'):
                entry['emission_source'] = str(path.relative_to(ROOT)) + ':1'
                entry['raw_summary'] = raw.decode().splitlines()[0]
                match = pattern.search(entry['raw_summary'])
                if match:
                    values = match.groups()
                    entry['emission'] = dict(generator_l1_on_hits=float(values[0]),
                                             generator_beats_copy_fraction=float(values[1]),
                                             generator_mixture_weight_on_hits=float(values[2]),
                                             emitted_hits=int(values[3]), fresh_hits=int(values[4]),
                                             false_drops=int(values[5]))
            else:
                entry['history_probe_source'] = str(path.relative_to(ROOT))
                entry['history_probes'] = [json.loads(line) for line in raw.decode().splitlines() if line.startswith('{')]
        result['scratch_D_teacher_consequence_logs'].append(entry)
    recall = {}
    for filename in ('check_recall_curve.log', 'check_recall_s8_36k.log'):
        path = ROOT / 'artifacts/eda/levers_logs' / filename
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        for lineno, line in enumerate(raw.decode().splitlines(), 1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for name, data in obj.items():
                if isinstance(data, dict) and 'recallable' in data:
                    recall[name] = {'capture': data['recallable']['recall_capture'],
                                    'n': data['recallable']['n'],
                                    'source': f'{path.relative_to(ROOT)}:{lineno}',
                                    'same_slot': data.get('same_slot'), 'moved_slot': data.get('moved_slot')}
    result['memory_recall_capture_curves'] = recall
    result['presentation_counts_not_compute_equivalence'] = {
        'R56_patch_predictor': {'batch':128, 'frames':4, 'predicted_steps_per_window':2, 'frame_targets_per_update':256},
        'legacy_scratch_short': {'batch':40, 'frames':6, 'predicted_steps_per_window':5, 'frame_targets_per_update':200},
        'legacy_long': {'batch':40, 'frames':16, 'predicted_steps_per_window':15, 'frame_targets_per_update':600},
        'IC_PI_extension': {'batch':16, 'frames':16, 'predicted_steps_per_window':15, 'frame_targets_per_update':240},
    }
    result['sources_sha256'] = sources
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(OUT)
    for row in result['ic_pi_motion']:
        r = row['real']
        print(row['family'], row['seed'], row['incremental_update'],
              'valid', r['valid'], 'move', r['valid_move'], 'cow', r['cow_valid_move'])


if __name__ == '__main__':
    main()
