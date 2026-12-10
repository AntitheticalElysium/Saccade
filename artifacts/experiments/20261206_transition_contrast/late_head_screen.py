"""Same final-call head screen trained on native or teacher-noised solver features."""
import json
from collections import defaultdict

import numpy as np
import torch

from saccade import model as M

from .craftax_pairs import CHECKPOINTS,HERE,L,load
from .head_screen import fit,metrics
from .sampler_trace import trace


@torch.inference_mode()
def capture():
    torch.set_num_threads(2)
    M.FunctionalMamba3.forward=L.mamba3_cpu
    model,cfg=load(CHECKPOINTS['caer_paper'])
    previous=json.loads((HERE/'run/sampler_trace.json').read_text())['caer_paper']
    bank=np.load(L.HERE/'bank.npz')
    a={'native':[],'oracle':[]}; truth=[]; scenes=[]; groups=[]
    for case in previous:
        i=case['case'];row=bank['rows'][i];cohort=case['cohort']
        slot=L.CV.MINING[cohort.split('_')[0]][2]
        hist,key,r,d,fx,future=L.history_frames(model,cfg,row,bank['endpoints'][i])
        reads,record=L.record_tape(model,hist.p,slot)
        prior,belief=L.belief_tape(model,hist,key,r,d,reads)
        for source in a:
            _,h=trace(model,cfg,hist,key,fx,prior,belief,record,future,[slot,int(row[-1])],303600+i,
                      source=='oracle',capture_stem=True,stem_at=cfg['edm']['sampler']['steps']-1)
            a[source].append(h)
        truth.append(future.p.numpy());scenes.append(case['episode']);groups.append(cohort)
        if len(scenes)%12==0: print('captured',len(scenes),cohort,flush=True)
    return {k:np.stack(v).astype('float64') for k,v in a.items()}, np.stack(truth), np.asarray(scenes), np.asarray(groups), model.denoiser.out[0]


def main():
    features,y,episodes,cohorts,layer=capture()
    w,b=layer.weight.detach().numpy(),layer.bias.detach().numpy()
    pred={k:x@w.T+b for k,x in features.items()}
    features={k:np.concatenate([x,np.ones_like(x[...,:1])],-1) for k,x in features.items()}
    arms={k:pred['native'].copy() for k in ('native_checkpoint','oracle_uniform','oracle_paired','native_uniform','native_paired')}
    for owners in np.array_split(np.random.default_rng(30366).permutation(np.unique(episodes)),4):
        test=np.isin(episodes,owners)
        for mode,value in arms.items():
            if mode=='native_checkpoint':continue
            source,objective=mode.split('_')
            update=fit(features[source][~test],y[~test],pred[source][~test],objective)
            value[test]+=features['native'][test]@update
    out=defaultdict(dict)
    for k in dict.fromkeys(cohorts):
        indices=np.flatnonzero(cohorts==k)
        for arm,predictions in arms.items():
            rows=[metrics(y[i],predictions[i]) for i in indices]
            out[k][arm]={m:float(np.mean([r[m] for r in rows if r[m] is not None])) for m in rows[0]}
        print(k,{arm:[round(z[m],3) for m in ('pair_assignment','effect_error','quiet_error')] for arm,z in out[k].items()},flush=True)
    (HERE/'run/late_head_screen.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
