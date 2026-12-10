"""Observed native H1-profile aliases versus opened delayed terminal forecasts."""
from pathlib import Path
import hashlib,json
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    torch.set_num_threads(2)
    p=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/reward_dev.pt';q=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/dev.pt'
    d=torch.load(p,map_location='cpu',weights_only=False,mmap=True);panel=torch.load(q,map_location='cpu',weights_only=False,mmap=True)
    roots=[tuple(x) for x in d['roots']]
    assert len(roots)==200 and all(tuple((r['seed'],r['step']))==x for r,x in zip(panel['roots'],roots))
    reward=torch.round(d['reward']*10).long();terminal=d['terminated'].long()
    groups={}
    for i in range(200):groups.setdefault(tuple(torch.cat([reward[i],terminal[i]]).tolist()),[]).append(i)
    pairs=[]
    for ids in groups.values():
        for pos,i in enumerate(ids):
            for j in ids[:pos]:
                if roots[i][0]==roots[j][0]:continue
                dist={str(h):float((panel['P'][i,:,h-1]-panel['P'][j,:,h-1]).abs().max()) for h in (1,4,8,16)}
                pairs.append(dict(i=i,j=j,root_i=roots[i],root_j=roots[j],max_action_death_difference=dist))
    out=dict(roots=200,episodes=len(set(x[0] for x in roots)),distinct_observed_H1_profiles=len(groups),
        roots_in_repeated_H1_profile_groups=sum(len(v) for v in groups.values() if len(v)>1),
        cross_episode_pairs_with_same_observed_H1_profile=len(pairs),
        those_with_delayed_death_difference_at_least_point25={str(h):sum(r['max_action_death_difference'][str(h)]>=.25 for r in pairs) for h in (1,4,8,16)},
        examples=sorted(pairs,key=lambda x:x['max_action_death_difference']['16'],reverse=True)[:5],
        interpretation='Same observed H1 reward+terminal vectors are not proven equal conditional laws: reward has one branch/action. P(death) uses the existing P32 fan. Pairs share roots and are not independent statistical samples. No fitting or equivalence labels supplied to a learner.',
        source_sha256={str(p.relative_to(ROOT)):sha(p),str(q.relative_to(ROOT)):sha(q),str(Path(__file__).relative_to(ROOT)):sha(__file__)})
    (HERE/'native_aliases.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('source_sha256','examples')}))
if __name__=='__main__':run()
