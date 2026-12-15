"""Inspect the denoising trajectory, with an oracle at each intermediate query."""
import argparse
import json
from unittest.mock import patch

import numpy as np
import torch

from .craftax_pairs import CHECKPOINTS,HERE,L,geometry,load
from saccade import model as M


def trace(model,cfg,hist,a,fix,prev,belief,rec,future,slots,seed,oracle,capture_stem=False,stem_at=0):
    den=model.denoiser
    native=den.step
    noise=None
    observations=[]
    hidden=[]
    def tap(_layer,inputs):hidden.append(inputs[0].detach())
    def step(parts,code,prev_action,memory,fixation,cache,*args,**kwargs):
        nonlocal noise
        queried=cache['t']==L.P
        if queried:
            if noise is None: noise=(parts[0].clone(),parts[2].clone())
            signal=int(code[0,0])%(den.k_max+1)
            tau=signal/den.k_max
            if oracle and signal:
                p,v=(q.repeat_interleave(L.DRAWS,dim=0)[:,None] for q in (future.p,future.v))
                parts=((1-tau)*noise[0]+tau*p,parts[1],(1-tau)*noise[1]+tau*v)
        out=native(parts,code,prev_action,memory,fixation,cache,*args,**kwargs)
        if queried:
            observations.append(dict(signal=tau,estimate=geometry(out[0][0][:,0],future,slots),
                                     state=geometry(parts[0][:,0],future,slots)))
        return out
    handle=den.out[0].register_forward_pre_hook(tap) if capture_stem else None
    try:
        with patch.object(den,'step',step):
            L.physical(model,cfg,hist,a,fix,prev,belief,rec,None,[(L.NOOP,0),(L.DO,1)],
                       torch.Generator().manual_seed(seed),False)
    finally:
        if handle is not None:handle.remove()
    assert len(observations)==cfg['edm']['sampler']['steps']
    if capture_stem:
        assert len(hidden)==L.P+len(observations)
        return observations,hidden[L.P+stem_at][:,0].reshape(2,L.DRAWS,81,-1).numpy()
    return observations,None


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cap',type=int,default=12)
    p.add_argument('--arm',choices=tuple(CHECKPOINTS))
    args=p.parse_args()
    torch.set_num_threads(2)
    M.FunctionalMamba3.forward=L.mamba3_cpu
    cases=json.loads((HERE/'run/craftax_pairs.json').read_text())['control']['rows']
    bank=np.load(L.HERE/'bank.npz')
    cohorts=('coal_1','stone_2','stone_1')
    selected=[r for c in cohorts for r in [q for q in cases if q['cohort']==c][:args.cap]]
    destination=HERE/'run/sampler_trace.json'
    out=json.loads(destination.read_text()) if args.arm and destination.exists() else {}
    bank_rows={k:[] for k in cohorts}
    for name,path in CHECKPOINTS.items():
        if args.arm and args.arm!=name:continue
        model,cfg=load(path)
        rows=[]
        for case in selected:
            i=case['case'];row=bank['rows'][i]; slots=case['slots']
            hist,a,r,d,fix,future=L.history_frames(model,cfg,row,bank['endpoints'][i])
            reads,rec=L.record_tape(model,hist.p,slots[0])
            prev,belief=L.belief_tape(model,hist,a,r,d,reads)
            trial={}
            for mode in ('native','oracle'):
                trial[mode],h=trace(model,cfg,hist,a,fix,prev,belief,rec,future,slots,303600+i,mode=='oracle',
                                    capture_stem=name=='control' and mode=='native')
                if h is not None:
                    bank_rows[case['cohort']].append((h.astype('float16'),future.p.numpy(),case['episode']))
            for metric,v in case['first'].items():
                if name=='control':np.testing.assert_allclose(trial['native'][0]['estimate'][metric],v,atol=1e-6,rtol=0)
                np.testing.assert_allclose(trial['native'][0]['estimate'][metric],trial['oracle'][0]['estimate'][metric],atol=0,rtol=0)
            rows.append(dict(case=i,cohort=case['cohort'],episode=case['episode'],**trial))
            if len(rows)%args.cap==0:print(name,case['cohort'],len(rows),flush=True)
        out[name]=rows
        destination.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        if name=='control':
            bits={}
            for label,group in bank_rows.items():
                h,y,e=zip(*group)
                bits.update({f'{label}_features':np.stack(h),f'{label}_targets':np.stack(y),f'{label}_episode':np.array(e)})
            bits.update(weight=model.denoiser.out[0].weight.detach().numpy(),bias=model.denoiser.out[0].bias.detach().numpy())
            np.savez(HERE/'run/craftax_head_bank.npz',**bits)


if __name__=='__main__':main()
