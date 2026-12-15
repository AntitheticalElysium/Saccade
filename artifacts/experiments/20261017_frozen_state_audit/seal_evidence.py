"""Seal only this independent audit; inspect live sources without changing them."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EDA = ROOT / 'artifacts/eda/frozen_state_audit_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    source = {}
    for filename in ('SOURCE_SNAPSHOT.json', 'ADDITIONAL_SOURCES.json'):
        source.update(json.loads((HERE / filename).read_text())['sources'])
    checks = {}
    for name, item in source.items():
        snapshot = HERE / 'source_snapshot' / name
        assert sha(snapshot) == item['sha256']
        checks[name] = {'reviewed_sha256': item['sha256'],
                        'live_sha256_at_seal': sha(ROOT / name)}
    python_files = sorted(HERE.glob('*.py'))
    for path in python_files:
        ast.parse(path.read_text())
    all_files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'MANIFEST.json')
    all_files += sorted(p for p in EDA.iterdir() if p.is_file())
    log_paths = [ROOT / f'artifacts/eda/spatial_encoder_v1/{name}/metrics.jsonl'
                 for name in ('stage2_full_sig_s1', 'stage2_full_sig_s2',
                              'stage2_rawpred_s1', 'stage2_rawpred_s2')]
    result = {
        'date': '2026-10-17', 'device': 'CPU only', 'real_model_forward_passes': 0,
        'model_optimizer_steps': 0, 'simulator_calls': 0,
        'active_experiment_edits': False, 'sealed_data_access': False,
        'snapshot_integrity_verified': True, 'own_python_syntax_verified': len(python_files),
        'source_versions': checks,
        'existing_log_inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in log_paths},
        'new_evidence_sha256': {str(p.relative_to(ROOT)): sha(p) for p in all_files},
        'limits': 'Live source changes may originate from concurrent work. Reviewed snapshots are preserved. Diagnosis label-file inventory is in consequence_labels.json; large stores were not fully rehashed.',
    }
    (HERE / 'MANIFEST.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'snapshots_verified': len(checks), 'new_files_hashed': len(all_files),
                      'live_source_differences_since_snapshot': [k for k, v in checks.items()
                          if v['reviewed_sha256'] != v['live_sha256_at_seal']]}, indent=2))


if __name__ == '__main__':
    main()
