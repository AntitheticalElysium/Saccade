"""Validate this audit's measurements and sources; no fitting or model calls."""
import hashlib
import json
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def run():
    geometry=json.loads((HERE/'geometry_results.json').read_text())
    manifest=json.loads((HERE/'frames_manifest.json').read_text())
    aliases=json.loads((HERE/'native_aliases.json').read_text())
    checked={}
    def check(path,digest):
        actual=sha(path)
        assert actual==digest,str(path)
        checked[str(Path(path).relative_to(ROOT))]=actual
    check(HERE/'measure_real_geometry.py',geometry['source_sha256'])
    check(HERE/'MEASUREMENT_PLAN.md',geometry['plan_sha256'])
    check(HERE/'raw_forks.pt',geometry['data_sha256'])
    check(ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_features.pt',geometry['train_calibration_sha256'])
    check(ROOT/'artifacts/lewm_m4_canonical/raw/joint/step-010000.pt',manifest['checkpoint_sha256'])
    for row in manifest['selected']:check(ROOT/row['file'],row['file_sha256'])
    for path,digest in aliases['source_sha256'].items():check(ROOT/path,digest)
    assert len({x['seed'] for x in manifest['selected']})==32
    data=torch.load(HERE/'raw_forks.pt',map_location='cpu',weights_only=False,mmap=True)
    assert len(data)==32
    assert all(tuple(x['next'].shape)==(4,17,81,192) for x in data)
    ids_path=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_ids.json'
    ids=json.loads(ids_path.read_text())
    features=torch.load(ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_features.pt',map_location='cpu',weights_only=False,mmap=True)
    if features['source_id']!=sha(ids_path):
        old=ids_path.with_name('native_ids_pre_static_shape_fix.json')
        assert features['source_id']==sha(old)
        assert ids['train']==json.loads(old.read_text())['train']
    assert len(ids['train'])==285
    generator=torch.Generator().manual_seed(2026101907)
    i=torch.randint(285,(2048,),generator=generator)
    j=(i+torch.randint(1,285,(2048,),generator=generator))%285
    same=sum(ids['train'][a]['episode']==ids['train'][b]['episode']
             for a,b in zip(i.tolist(),j.tolist()))
    assert same==0
    records={str(p.relative_to(ROOT)):sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='integrity.json'}
    result=dict(passed=True,source_and_input_checks=len(checked),checked=checked,
        measured_files_sha256=records,geometry_episode_seeds=32,calibration_pairs=2048,
        calibration_same_episode_pairs=same,
        calibration_distinct_episodes=len({x['episode'] for x in ids['train']}),
        source_ids_sha256=sha(ids_path),native_aliases_episode_count=aliases['episodes'],
        scope='CPU, no training, no model calls in verification, no sealed pool access; static syntax compilation only for proposed loss components')
    assert not torch.cuda.is_initialized()
    (HERE/'integrity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checked','measured_files_sha256')},indent=2))


if __name__=='__main__':run()
