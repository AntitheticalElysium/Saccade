"""WAKE_CONTROL_PLAN.md: input-defined deterministic wake-up subset of saved rows."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json
from pathlib import Path
import numpy as np
import craftax.craftax_classic.constants as C
from saccade.eval import s1 as S

A=importlib.import_module('artifacts.experiments.20261101_regression_localization.analyze')
T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
HERE=Path(__file__).resolve().parent


def main():
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200);so=np.r_[0,np.cumsum(L['ep_T']+1)]
    allrows=[]
    for e,n in enumerate(L['ep_T']):
        for t in range(8,int(n)+1):
            g=so[e]+t-1
            if L['s_sleep'][g] and L['s_body'][g,3]>=9 and not L['s_ach'][g,C.Achievement.WAKE_UP.value]:allrows.append((e,t))
    pool=set(T.AI.classes(L,np.random.default_rng(2031))['ach_WAKE_UP'])
    targets=np.array([L['s_ach'][so[e]+t,C.Achievement.WAKE_UP.value] for e,t in allrows])
    assert targets.all() and set(allrows)<=pool
    result={'source_rule_verified':True,'input_defined_contexts':len(allrows),'all_in_achievement_pool':True,
            'scope':'input-defined subset of a fixed uniformly capped cohort; no prediction-based selection',
            'timeline':{},'solver':{},'readout':{}}
    for folder,draws in [('timeline',2),('solver',4),('readout',2)]:
        for p in sorted((HERE/folder).glob('*.npz')):
            z=A.read(p,draws)
            if 'ach_WAKE_UP' not in z:continue
            x=z['ach_WAKE_UP'];g=so[x['ep']]+x['t']-1
            mask=L['s_sleep'][g]&(L['s_body'][g,3]>=9)&~L['s_ach'][g,C.Achievement.WAKE_UP.value].astype(bool)
            out={}
            for name,m in [('all',mask),('bright',mask&(L['s_light'][g]>=.7)&(L['s_light'][g+1]>=.7)),
                           ('dark',mask&(L['s_light'][g]<=.3)&(L['s_light'][g+1]<=.3))]:
                if not m.any():continue
                out[name]={'histories':int(m.sum()),'episodes':len(np.unique(x['ep'][m])),
                    **{k:A.AN.estimate(v[m],x['ep'][m]) for k,v in x.items() if k.startswith(('real_','gen_','truth_'))}}
            result[folder][p.stem]=out
    (HERE/'wake.json').write_text(json.dumps(result,indent=1)+'\n')
    for w in ('original','p1f','beta'):
        for pol in ('random','guided'):
            x=result['timeline'].get(f'{w}10_{pol}',{})
            print(w,pol,{g:(z['histories'],round(z['truth_reward']['mean'],3),round(z['real_reward_pos']['mean'],3),
                                round(z['gen_reward_pos']['mean'],3)) for g,z in x.items()},flush=True)
    print('saved',HERE/'wake.json',flush=True)


if __name__=='__main__':main()
