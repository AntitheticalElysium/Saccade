"""Read-only verification of corrected arms, parent pins and episode independence."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
BASE=OUT;OUT=BASE/'corrected_followthrough'

def run():
    settings();result=json.loads((OUT/'training/result.json').read_text());assert result['complete']
    source_ok={p:sha(ROOT/p)==v for p,v in result['source_sha256'].items()};assert all(source_ok.values())
    d=load(BASE/'targets.pt');groups={}
    for r in d['roots']:groups.setdefault(r['split'],set()).add(r['episode_id'])
    overlap={f'{a}/{b}':len(groups[a]&groups[b]) for i,a in enumerate(groups) for b in list(groups)[i+1:]}
    assert not any(overlap.values())
    summaries={}
    def equal(a,b):
        return a.keys()==b.keys() and all(torch.equal(a[n],b[n]) for n in a)
    for seed in (1,2):
        parent=load(PARENTS[seed])['world'];warm=load(OUT/f'training/s{seed}_warm.pt')
        assert equal(parent,warm['world'])
        a=load(OUT/f'training/s{seed}_simple_u0000.pt');b=load(OUT/f'training/s{seed}_regret_u0000.pt')
        assert equal(a['world'],b['world']) and equal(a['head'],b['head'])
        paired={}
        for u in (0,500,1000):
            a=load(OUT/f'training/s{seed}_simple_u{u:04d}.pt');b=load(OUT/f'training/s{seed}_regret_u{u:04d}.pt')
            paired[str(u)]=torch.equal(a['rng']['sampler'],b['rng']['sampler']);assert paired[str(u)]
        seed_result={}
        for arm in ('simple','regret'):
            q=load(OUT/f'training/s{seed}_{arm}_u1000.pt');assert q['update']==1000 and q['source_sha256']==result['source_sha256']
            assert q['head_coordinates']=='FIT_mean_plus_sqrtV_residual'
            diff={}
            for n,v in q['world'].items():
                cat='mamba' if '.mix.' in n else 'spatial' if '.space.' in n or '.mlp.' in n else 'input_position' if n in ('space','time') or n.startswith(('embed.','action.')) else 'norm' if n.startswith('norm.') or '.n1.' in n or '.n2.' in n or '.n3.' in n else 'unused_emission'
                diff[cat]=diff.get(cat,0.)+float((v.double()-parent[n].double()).square().sum())
            assert diff['mamba']>0 and diff['input_position']>0 and diff['unused_emission']==0
            seed_result[arm]=dict(update=q['update'],delta_squared_sum=diff,final_sha256=sha(OUT/f'training/s{seed}_{arm}_u1000.pt'))
        summaries[str(seed)]=dict(warm_parent_identical=True,initial_pair_identical=True,sampler_states_paired=paired,arms=seed_result)
    summary=dict(complete=True,source_pins_match=source_ok,episode_counts={s:len(v) for s,v in groups.items()},episode_overlap=overlap,seeds=summaries,
        valid_continuation_updates=4000,shared_head_only_warmup_updates=400,invalid_uncentered_attempt_saved_updates=1950,
        invalid_uncentered_attempt_possible_unsaved_updates=[0,49],scope='No model fitting; verifies corrected study without modifying original checkpoints')
    write(OUT/'verification.json',summary);log(stage='corrected_verification_complete',episode_counts=summary['episode_counts'],seeds=summaries)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
