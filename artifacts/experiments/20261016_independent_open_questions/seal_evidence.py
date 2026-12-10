"""Hash isolated evidence and verify previously recorded input identities."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/eda/independent_open_questions_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    old = json.loads((ROOT / 'artifacts/eda/spatial_bn_audit_v1/audit_manifest.json').read_text())
    expected = dict(old['hashes'])
    expected.update(json.loads((OUT / 'knn.json').read_text())['input_hashes'])
    checked = {p: {'expected': h, 'actual': sha(ROOT / p)} for p, h in expected.items()}
    checkpoint = 'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt'
    assert checked[checkpoint]['actual'] == old['checkpoint_sha256']
    assert all(v['expected'] == v['actual'] for v in checked.values())
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != 'MANIFEST.json')
    files += sorted(p for p in OUT.iterdir() if p.is_file())
    result = {
        'date': '2026-10-16', 'device': 'CPU only',
        'new_model_optimizer_steps': 0, 'new_simulator_rollouts': 0,
        'bn_recalibration': False, 'sealed_data_access': False,
        'registered_protocol_or_checkpoint_edits': False,
        'prior_evidence_and_knn_input_hashes_match': True,
        'checked_input_hashes': checked,
        'new_evidence_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
        'scope': 'File identity checks cover these listed inputs; raw corpus shards were not exhaustively rehashed.',
    }
    (HERE / 'MANIFEST.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'verified_inputs': len(checked), 'new_files_hashed': len(files),
                      'all_input_hashes_match': True}, indent=2))


if __name__ == '__main__':
    main()
