"""Seal independent recipe-audit evidence without touching active experiments."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EDA = ROOT / 'artifacts/eda/encoder_recipe_audit_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    recorded = {}
    for path in EDA.glob('*.json'):
        d = json.loads(path.read_text())
        for key in ('sources_sha256', 'audit_sources_sha256', 'inputs_sha256'):
            for name, digest in d.get(key, {}).items():
                if isinstance(digest, str):
                    recorded.setdefault(name, set()).add(digest)
    live = {}
    for name, hashes in recorded.items():
        p = ROOT / name
        if p.is_file() and p.suffix in ('.py', '.json', '.md', '.sh', '.log'):
            actual = sha(p)
            live[name] = {'recorded_sha256': sorted(hashes), 'live_sha256': actual,
                          'matches_a_recorded_version': actual in hashes}
    files = sorted(p for p in HERE.rglob('*') if p.is_file() and p.name != 'MANIFEST.json')
    files += sorted(p for p in EDA.iterdir() if p.is_file())
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text())
    result = {
        'date': '2026-10-17', 'cpu_only': True, 'model_forward_passes': 0,
        'training_or_fitting': False, 'simulator_calls': 0, 'active_file_edits': False,
        'sealed_evaluation_access': False,
        'source_identity_checks': live,
        'new_evidence_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
        'limits': ['Historical artifacts, metadata and logs are evidence; no new model scores were generated.',
                   'Source/version hashes recorded in individual JSON outputs retain the reviewed identities.',
                   'Raw observation shards and all historical checkpoint bytes were not exhaustively rehashed.',
                   'Live source edits may occur concurrently; mismatches are reported, not overwritten.'],
    }
    (HERE / 'MANIFEST.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'new_files_hashed': len(files), 'source_files_checked': len(live),
                      'live_source_version_changes': [name for name, v in live.items()
                          if not v['matches_a_recorded_version']]}, indent=2))


if __name__ == '__main__':
    main()
