"""Same-history Craftax micro-audit on frozen control and CAER continuations."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import model as M, train as T

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
L = importlib.import_module('artifacts.experiments.20261119_increment_localization.localize')
CHECKPOINTS = {k: EXP/'20261206_steering_culprit/run'/f'p15_{k}'/f'p15_{k}.pt'
               for k in ('control','caer_paper')}


def load(path):
    ck=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    cfg=ck['cfg']
    cfg['belief']['backend']='reference'
    model=M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    return model,cfg


def geometry(z, future, slots):
    actual=future.p[:,slots].float()
    pred=z[:,slots].float().reshape(2,L.DRAWS,len(slots),-1)
    change=actual[1]-actual[0]
    scale=change.square().sum(-1).sqrt().clamp_min(1e-8)
    unit=change/scale[:,None]
    along=((pred-actual[0])*unit).sum(-1)/scale
    off=torch.linalg.vector_norm(pred-actual[0]-along[...,None]*change,dim=-1)/scale
    error=torch.linalg.vector_norm(pred-actual[:,None],dim=-1)/scale
    gap=along[1]-along[0]
    effect_error=torch.linalg.vector_norm(pred[1]-pred[0]-change,dim=-1)/scale
    return {k:v.mean(0).tolist() for k,v in (
        ('hold_along',along[0]),('do_along',along[1]),('action_gap',gap),('midpoint_bias',(along[1]+along[0])/2-.5),
        ('hold_off_axis',off[0]),('do_off_axis',off[1]),('hold_error',error[0]),('do_error',error[1]),
        ('contrast_error',effect_error),('hold_wrong_side',(along[0]>=.5).float()),('do_correct_side',(along[1]>=.5).float()))}


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(2)
    M.FunctionalMamba3.forward=L.mamba3_cpu
    bank=np.load(L.HERE/'bank.npz')
    names,rays,endpoints=(bank[k] for k in ('kind','rows','endpoints'))
    inds=[]
    for name in L.COHORTS:
        available=np.flatnonzero(names==name)
        inds += np.random.default_rng(30360).choice(available,16,replace=False).tolist()
    arms={}
    started=perf_counter()
    for name,path in CHECKPOINTS.items():
        model,cfg=load(path)
        rows=[]
        for i in inds:
            cohort,row=str(names[i]),rays[i]
            target=L.CV.MINING[cohort.split('_')[0]][2]
            hist,a,r,d,fix,future=L.history_frames(model,cfg,row,endpoints[i])
            reads,rec=L.record_tape(model,hist.p,target)
            prev,belief=L.belief_tape(model,hist,a,r,d,reads)
            first,final=L.physical(model,cfg,hist,a,fix,prev,belief,rec,None,[(L.NOOP,0),(L.DO,1)],
                  torch.Generator().manual_seed(303600+i),False)
            slots=[target,int(row[-1])]
            rows.append(dict(case=i,cohort=cohort,episode=int(row[0]),t=int(row[1]),slots=slots,
                    encoded_delta=(future.p[1,slots]-future.p[0,slots]).float().norm(dim=-1).tolist(),
                    first=geometry(first,future,slots),final=geometry(final,future,slots)))
            if len(rows)%16==0:print(name,cohort,len(rows),round(perf_counter()-started),flush=True)
        arms[name]=dict(sha256=T.file_sha256(path),rows=rows)
        (HERE/'run/craftax_pairs.json').write_text(json.dumps(arms,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':evaluate()
