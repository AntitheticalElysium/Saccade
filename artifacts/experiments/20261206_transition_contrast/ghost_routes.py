"""Separate Pac-Man's self-fed ghost loss by conditioning route, on CPU."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

HERE=Path(__file__).resolve().parent
F=importlib.import_module('artifacts.experiments.20261206_demo_failure_audit.frozen')
SHORT=importlib.import_module('artifacts.experiments.20261206_v3_result_audit.short_prefix')
ARMS=('free','denoiser_record_real','belief_record_real','cache_real','factual_feedback')


@torch.inference_mode()
def replay(model,cfg,episodes,rows,snaps,arm,seed):
    cache,carry,belief,raw,_,shapes=F.FIRST.P.stack_snaps(snaps)
    free_record=raw;real_record=raw
    first=torch.zeros((len(rows),1),dtype=torch.bool)
    rng=torch.Generator().manual_seed(seed)
    horizon=16
    looks=D.fixation_prior(np.random.default_rng(seed),(len(rows),horizon))
    streams=[[(i,i+1,t+u,*looks[j,u]) for u in range(horizon)] for j,(i,t) in enumerate(rows)]
    data=T.tensors(D.gather(episodes,streams),F.CPU)
    target=model.perception(data['frames'],data['fixation'])
    values=[]
    for t in range(horizon):
        at=slice(t,t+1);pa=data['prev_action'][:,at];fx=data['fixation'][:,at]
        true_parts=tuple(z[:,at] for z in target.parts())
        den_record=real_record if arm in ('denoiser_record_real','factual_feedback') else free_record
        memory=(model.belief.memory(belief),den_record[:,None])
        gen=M.sample(model.denoiser,shapes,pa,memory,fx,cache,cfg,rng)
        values.append(gen[0][:,0])
        cache_input=true_parts if arm in ('cache_real','factual_feedback') else gen
        cache=M.context_pass(model.denoiser,cache_input,pa,memory,fx,cache,cfg,rng)
        _,next_free=model.record.scan(model.record.input(*gen[:2],fx),first,free_record)
        _,next_real=model.record.scan(model.record.input(*true_parts[:2],fx),first,real_record)
        free_record,real_record=next_free[:,0],next_real[:,0]
        belief_input=true_parts if arm=='factual_feedback' else gen
        belief_record=next_real if arm in ('factual_feedback','belief_record_real') else next_free
        emb=model.belief.percept_embed(M.Percept(*belief_input,fx),belief_record)
        outcome=model.outcome.features(belief[:,0],emb[:,0])
        reward=model.outcome.sample_reward(outcome,rng)
        done=torch.rand(len(rows),generator=rng)>model.outcome.cont_logit(outcome,reward).sigmoid()
        if arm=='factual_feedback':reward,done=data['reward'][:,t],data['terminated'][:,t]
        out,carry=model.belief(model.belief.tokens(emb,reward[:,None],done[:,None],data['action'][:,at]),carry)
        belief=out[:,-1:]
    return torch.stack(values,1),target.p


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model,cfg=load_world(F.V2,F.CPU)
    reader=StateReader(F.READER)
    eps=D.load_split(cfg)['dev']
    old=json.loads((F.HERE/'run/frozen_v2.json').read_text())['open_starts']
    rows=[old[j] for j in np.random.default_rng(30376).choice(len(old),12,replace=False)]
    actual=[];pred={k:[] for k in ARMS}
    started=perf_counter()
    for j in range(0,len(rows),6):
        subset=rows[j:j+6]
        snaps=[SHORT.warm_short(model,cfg,eps,i,t,96) for i,t in subset]
        zero=None
        for name in ARMS:
            z,x=replay(model,cfg,eps,subset,snaps,name,30377+j)
            if zero is None:
                zero=z[:,0].clone()
                actual.append(F.readings(reader,x)['named'])
            else:torch.testing.assert_close(z[:,0],zero,rtol=0,atol=0)
            pred[name].append(F.readings(reader,z)['named'])
        print('completed ghost pairs',j+len(subset),round(perf_counter()-started),flush=True)
    true=np.concatenate(actual)
    predictions={k:np.concatenate(v) for k,v in pred.items()}
    base=predictions['free']
    detail={}
    for name,v in predictions.items():
        m=true[:,8:];found=v[:,8:];b=base[:,8:]
        late=m.sum((1,2)).clip(1)
        diff=((~found&m).sum((1,2))-(~b&m).sum((1,2)))/late
        detail[name]={'late_miss_rate':float((~found&m).sum()/m.sum()),'late_false_named_rate':float((found&~m).sum()/(~m).sum()),
                      'late_paired_miss_delta':F.interval(diff),
                      'late_named_per_frame':float(found.sum(-1).mean()),
                      'transitions_per_frame':float((v[:,1:]!=v[:,:-1]).sum(-1).mean())}
    result={'roots':rows,'first_frame_bitwise_paired':True,'detail':detail}
    (HERE/'run/ghost_routes.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
