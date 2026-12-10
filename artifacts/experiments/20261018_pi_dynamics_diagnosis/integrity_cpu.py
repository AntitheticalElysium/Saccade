"""Verify recorded inputs, upstream execution contracts, and original weights."""
from common import *
import subprocess

def run():
    files=['decoded_actual.pt',*[f'decoded_{n}.pt'for n in NAMES],'state_flags.pt','replayed_truth.pt',
        'diagnosis.json','per_root.pt','simulator_fan.pt','fan_scores.json','fan_per_root.pt',
        'localization.json','localization_per_root.pt','qualification.json','figure_provenance.json']
    records={};expect={}
    for fn in files:
        path=OUT/fn;z=json.loads(path.read_text())if path.suffix=='.json'else load(path)
        refs=z.get('source_sha256',{})
        for k,v in refs.items():
            assert k not in expect or expect[k]==v,('conflicting recorded versions',k)
            expect[k]=v
        records[fn]=len(refs)
    for name in NAMES:
        z=load(OLD/f'matched_{name}.pt');assert z['BN_modules']==0 and z['depth1_teacher_recursive_bit_equal']
        assert z['module_digest_before']==z['module_digest_after']
        for k,v in z['source_sha256'].items():
            assert k not in expect or expect[k]==v,('new/upstream mismatch',k)
            expect[k]=v
        records['upstream/matched_'+name]=len(z['source_sha256'])
    checked={}
    for name,digest in expect.items():
        actual=sha(ROOT/name);assert actual==digest,('input hash changed',name);checked[name]=actual
    tracked=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    assert not tracked,tracked
    docs=pins([ROOT/'artifacts/experiments/NOTEBOOK.md',ROOT/'artifacts/experiments/WHITEBOARD.md'])
    write(OUT/'integrity.json',dict(complete=True,records=records,unique_verified_inputs=len(checked),verified_inputs=checked,
        checkpoints_match_original_execution_contracts=True,tracked_worktree_changes=tracked,original_document_sha256=docs,
        scope='CPU semantic analysis and simulator forks only. No original checkpoint/source/document write. Existing sealed evaluation sets untouched.',
        source_sha256=pins([Path(__file__),HERE/'common.py'])))
    print(json.dumps(dict(complete=True,unique_verified_inputs=len(checked),records=len(records),checkpoints_unchanged=True)),flush=True)
if __name__=='__main__':run()
