"""Validate the completed frozen longer-history and stochastic-access followups."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
def run():
    seen={};checked=[]
    def add(p,z):
        for k,v in z.get('source_sha256',{}).items():
            if k in seen:assert seen[k]==v,(k,'inconsistent source versions')
            seen[k]=v
        checked.append(str(p.relative_to(ROOT)))
    for n in NAMES:
        for stem in ('long_history','long_heads','map_features','map_heads'):
            p=OUT/f'{stem}_{n}.pt';z=load(p);assert z.get('complete',True);add(p,z)
        for stem in ('long_history','map_features'):
            z=load(OUT/f'{stem}_{n}.pt');assert z['BN_modules']==0 and z['causal_dummy_effect']==0
            assert z['world_digest_before']==z['world_digest_after']
    for n in ('long_scores','long_rank_intervals','long_phase','stochastic_access','stochastic_counts'):
        p=OUT/f'{n}.json';z=json.loads(p.read_text());assert z['complete'];add(p,z)
    for p,h in seen.items():assert sha(ROOT/p)==h,(p,'changed source/input')
    write(OUT/'followup_integrity.json',dict(complete=True,accepted_artifacts=len(checked),source_inputs=len(seen),all_hashes_match=True,
        source_sha256=pins([Path(__file__)]),checked_artifacts=checked,scope='Matched fresh FP32 frozen followups; count aggregation is preserved as an inconclusive calibration failure.'))
    print(json.dumps(dict(integrity='passed',artifacts=len(checked),sources=len(seen))),flush=True)
if __name__=='__main__':run()
