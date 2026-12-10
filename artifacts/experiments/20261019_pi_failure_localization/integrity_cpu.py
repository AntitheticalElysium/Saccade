"""Validate accepted localization artifacts and immutable input identities."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *

def run():
    torch.set_num_threads(4);checks=[];seen={}
    def add(p,z):
        for k,v in z.get('source_sha256',{}).items():
            if k in seen:assert seen[k]==v,(k,'inconsistent declared source versions')
            seen[k]=v
        checks.append(str(p.relative_to(ROOT)))
    for name in NAMES:
        for stem in ('train_features','probes','feedback'):
            p=OUT/f'{stem}_{name}.pt';z=load(p);assert z['complete'];add(p,z)
        f=load(OUT/f'feedback_{name}.pt');assert f['native_all_depths_bit_equal'] and f['fresh_semantics_bit_equal'] and f['depth1_all_arms_bit_equal']
        assert f['BN_modules']==0 and f['causal_dummy_effect']==0 and f['world_digest_before']==f['world_digest_after']
        t=load(OUT/f'train_features_{name}.pt');assert t['cached_belief_bit_equal'] and t['world_digest_before']==t['world_digest_after']
    for nm in ('scores','rank_intervals','increments','phase_identifiability','arrival_provenance','simulator_mask'):
        p=OUT/f'{nm}.json';z=json.loads(p.read_text());assert z['complete'];add(p,z)
    for p,h in seen.items():assert sha(ROOT/p)==h,(p,'changed input/source')
    tape=load(OUTCOME/'train_tape.pt');panel=load(BASE/'panel.pt');assert not set(tape['episode_id'])&{r['episode_id'] for r in panel['roots']}
    assert len({r['episode_id'] for r in panel['roots']})==200
    intervals=json.loads((OUT/'rank_intervals.json').read_text())
    assert all(v['valid_bootstraps']==4000 for n in intervals['models'].values() for e in n.values() for q in e.values() for r in q.values() for v in r.values())
    write(OUT/'integrity.json',dict(complete=True,accepted_artifacts=len(checks),unique_source_inputs=len(seen),all_hashes_match=True,world_checkpoint_hashes_match=True,
        TRAIN_DEV_episode_overlap=0,DEV_independent_episodes=200,bootstrap_all_4000_valid=True,checked_artifacts=checks,
        scope='Accepted two diagnostics and CPU supplements; rejected attempts and unfinished longer-history study are not accepted results.'))
    print(json.dumps(dict(integrity='passed',artifacts=len(checks),unique_inputs=len(seen))),flush=True);assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
