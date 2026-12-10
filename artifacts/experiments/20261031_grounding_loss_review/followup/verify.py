"""Close identities and matched-arm contracts after all fixed-budget jobs, before interpretation."""
import hashlib
import json
from pathlib import Path
import torch
from saccade import train as TR

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def main():
    arms=('MM','NM','MN','NN','BM','SM')
    ids={a:json.loads((HERE/a/'identity.json').read_text()) for a in arms}
    for key in ('base_sha256','updates','steps','streams','frames','batches_sha256','rng_sequence_sha256'):
        assert len({x[key] for x in ids.values()})==1,(key,{a:d[key] for a,d in ids.items()})
    assert ids['MM']['updates']==256 and ids['MM']['frames']==262144
    for a,d in ids.items():
        assert d['parity']['full_gradient_max_abs']==0 and d['seconds']<600
        logs=[json.loads(line) for line in (HERE/a/'log.jsonl').read_text().splitlines()]
        assert len(logs)==256 and [r['step'] for r in logs]==list(range(1,257))
        assert logs[-1]['frames']==262144
        for file,sha in d['source_sha256'].items():
            if file.endswith('PLAN.md'):continue # explicitly documented amendments are retained in each identity
            assert TR.file_sha256(ROOT/file)==sha,(a,file)
        for key,filename in [('beta_wrapper_sha256','beta_fork.py'),('strength_wrapper_sha256','strength_fork.py')]:
            if key in d:assert d[key]==TR.file_sha256(HERE/filename),(a,key)
        meta=json.loads((HERE/f'{a}_counter_identity.json').read_text())
        assert meta['checkpoint_sha256']==TR.file_sha256(HERE/a/'endpoint.pt')
        assert meta['script_sha256']==TR.file_sha256(HERE/'read_panel.py')
        for suffix,sha in meta['output_sha256'].items():
            assert sha==TR.file_sha256(HERE/f'{a}_{suffix}.json'),(a,suffix)
    helper_files=['saccade/model.py','saccade/train.py','saccade/data.py','saccade/eval/s1.py',
        'artifacts/eda/replay.py','artifacts/experiments/20261030_decoder_diagnosis/checks.py',
        'artifacts/experiments/20261031_fovea_shortcut_review/evaluate.py',
        'artifacts/experiments/20261030_fovea_placement/placement_map.py',
        'artifacts/experiments/20261029_generation_diagnosis/catalogue.py']
    files=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='manifest.json']
    result={'matched_fields':{k:ids['MM'][k] for k in ('base_sha256','updates','steps','streams','frames','batches_sha256','rng_sequence_sha256')},
        'all_full_gradient_parity_checks_exact':True,'all_fixed_budgets_complete':True,'torch':str(torch.__version__),
        'total_training_seconds':sum(d['seconds'] for d in ids.values()),'identities':ids,
        'helper_sha256':{p:TR.file_sha256(ROOT/p) for p in helper_files},
        'artifact_sha256':{str(p.relative_to(HERE)):TR.file_sha256(p) for p in files}}
    (HERE/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['matched_fields'],indent=2));print('all six matched arms verified')


if __name__=='__main__':main()
