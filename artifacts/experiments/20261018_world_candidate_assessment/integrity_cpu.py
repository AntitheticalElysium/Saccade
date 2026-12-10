"""Verify saved evidence and source identities; no simulator or model forward."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import datetime,json,subprocess,torch
from shared import ROOT,HERE,OUT,CORE,ALL,CHECKPOINTS,load,write,sha,pins

def run():
    torch.set_num_threads(2)
    docs={p.name:json.loads(p.read_text()) for p in OUT.glob('*.json') if p.name!='integrity.json'}
    refs=[]
    def visit(x,owner):
        if isinstance(x,dict):
            for k,v in x.items():
                if k=='source_sha256':
                    refs.extend((owner,p,h) for p,h in v.items())
                else:visit(v,owner)
        elif isinstance(x,list):
            for v in x:visit(v,owner)
    for name,data in docs.items():visit(data,name)
    # Small semantic caches also pin the large original trajectory arrays.
    for name in ALL:
        p=OUT/f'recursive_{name}.pt';visit(load(p),p.name)
    enter_inputs=[ROOT/'artifacts/experiments/20261015_whiteboard/pi_canvas.py',
        ROOT/'artifacts/experiments/20261015_whiteboard/pi_innov_train.py',
        ROOT/'artifacts/experiments/20261015_whiteboard/PI_ENTER_PREREG.md',
        ROOT/'artifacts/eda/levers_codebooks_v1/raw_K4096.pt']
    enter_training_pins={}
    for seed in (1,2):
        head=ROOT/f'artifacts/eda/oracle_v1/transport/pi_seed{seed}/innov_u1500.pt'
        enter_inputs.append(head)
        contract=load(head)['contract']
        declared=contract['sources_inputs']
        visit({'source_sha256':declared},f'PI_ENTER content head seed{seed}')
        enter_training_pins[str(seed)]=declared
    actual={p:sha(ROOT/p) for p in sorted({p for _,p,_ in refs})}
    exceptions=[];unresolved=[]
    for owner,p,h in refs:
        if actual[p]==h:continue
        snapshot=HERE/'teacher_gpu_attempt1.py'
        if owner=='parity_diagnostic.json' and p==str((HERE/'teacher_gpu.py').relative_to(ROOT)) and sha(snapshot)==h:
            exceptions.append(dict(artifact=owner,original_path=p,expected=h,preserved_snapshot=str(snapshot.relative_to(ROOT))))
        else:unresolved.append(dict(artifact=owner,path=p,expected=h,actual=actual[p]))
    assert not unresolved,unresolved
    checks={};rng=[]
    for name in CORE:
        m=docs[f'matched_{name}.json']
        assert m['depth1_teacher_recursive_bit_equal'] and m['causal_dummy_future_effect']==0 and m['BN_modules']==0
        assert m['module_digest_before']==m['module_digest_after']
        assert sha(CHECKPOINTS[name])==m['source_sha256'][str(CHECKPOINTS[name].relative_to(ROOT))]
        st=load(OUT/f'matched_{name}_progress.pt');assert st['done']==200
        if name!='D_parent_ref':rng.append(st['g'])
        checks[name]=dict(depth1_teacher_recursive_exact_all200=True,checkpoint_pin_matches=True,BN_modules=0,
            causal_dummy_effect=0,module_state_unchanged=True,historical_depth1=m['historical_depth1'])
    assert all(torch.equal(g,rng[0]) for g in rng)
    assert docs['matched_scores.json']['complete'] and docs['matched_complete.json']['complete']
    assert all(r['inherited_readout']['all_tensors_equal_to_scratch_seed7_initialization'] for r in docs['actor_contract.json']['worlds'].values())
    old=json.loads((ROOT/'artifacts/experiments/20261018_reassessment/MANIFEST.json').read_text())['files']
    manuscript={p:dict(previous_sha256=old[p]['sha256'],current_sha256=sha(ROOT/p)) for p in ('artifacts/experiments/WHITEBOARD.md','artifacts/experiments/NOTEBOOK.md')}
    assert all(x['previous_sha256']==x['current_sha256'] for x in manuscript.values())
    tracked=subprocess.run(['git','diff','--name-only'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.splitlines()
    staged=subprocess.run(['git','diff','--cached','--name-only'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.splitlines()
    assert not tracked and not staged,(tracked,staged)
    scripts=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))
    outputs=[p for p in OUT.iterdir() if p.is_file() and p.suffix in ('.json','.png','.svg') and p.name!='integrity.json']
    write(OUT/'integrity.json',dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        complete=True,source_references_checked=len(refs),unique_source_paths_checked=len(actual),
        historical_source_snapshots_resolved=exceptions,unresolved_hash_mismatches=[],world_checks=checks,
        all_four_stochastic_worlds_final_RNG_states_equal=True,original_manuscripts_unchanged=manuscript,
        PI_ENTER_current_recipe_and_head_sha256=pins(enter_inputs),PI_ENTER_head_training_pins_verified=enter_training_pins,
        tracked_diff_files=tracked,staged_diff_files=staged,
        scope='CPU reanalysis plus frozen GPU inference; no training, original checkpoint/source writes, simulator collection or sealed evaluation access',
        file_sha256=pins(scripts+outputs)))
    print(json.dumps(dict(complete=True,source_references_checked=len(refs),unique_source_paths_checked=len(actual),resolved_snapshots=len(exceptions),unresolved_hash_mismatches=0)),flush=True)

if __name__=='__main__':run()
