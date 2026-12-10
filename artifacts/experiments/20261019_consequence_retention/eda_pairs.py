"""Exploratory target-resolution audit; no labels used for fitting."""
import numpy as np
import torch
from study import HERE,write,sha
ROOT=HERE.parents[2]

def run():
    p=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/reward_dev.pt'
    d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    pairs=0;same=0;different=0;roots=set()
    for a in range(17):
        for b in range(a):
            eq=(d['reward'][:,a]-d['reward'][:,b]).abs()<1e-6
            eq&=d['terminated'][:,a]==d['terminated'][:,b]
            diff=(d['frames'][:,a]!=d['frames'][:,b]).flatten(1).any(1)
            pairs+=200;same+=int(eq.sum());different+=int((eq&diff).sum())
            roots.update(torch.where(eq&diff)[0].tolist())
    old=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/dev.pt'
    x=torch.load(old,map_location='cpu',weights_only=False,mmap=True)
    independent=len(set(d['roots'][i][0] for i in range(200)))
    delayed={str(h):int((x['P'][:,:,h-1].amax(1)-x['P'][:,:,h-1].amin(1)>1e-8).sum()) for h in (1,4,8,16)}
    values,counts=torch.unique(d['reward'],return_counts=True)
    out=dict(exploratory_after_first_EDA=True,root_episode_count=independent,
       within_root_action_pairs=pairs,identical_H1_reward_and_continuation_pairs=same,
       those_with_different_successor_pixels=different,roots_with_at_least_one_such_pair=len(roots),
       H1_reward_value_counts={str(float(v)):int(c) for v,c in zip(values,counts)},
       roots_with_action_varying_death_probability_by_horizon=delayed,
       source_sha256={str(p.relative_to(ROOT)):sha(p),str(old.relative_to(ROOT)):sha(old)},
       interpretation='Identical immediate outcomes do not constrain all visual changes. Different pixels need not be consequential; delayed labels come from the existing 32-key evaluation fan. No new simulator branches or training.')
    write(HERE/'target_resolution_eda.json',out)
    print({k:v for k,v in out.items() if k not in ('source_sha256','H1_reward_value_counts')})

if __name__=='__main__':run()
