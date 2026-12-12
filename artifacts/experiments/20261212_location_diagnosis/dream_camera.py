"""Read apparent camera movement in actual AP1 dreams with a known supplied pose."""
import sys
from importlib import import_module
from unittest.mock import patch
import json
import numpy as np
import torch
from .crossed import OUT,PARENT,E
from saccade import data as D,train as T,model as M,gaze_rollout as GR
dream=import_module('artifacts.experiments.20261211_orthogonal_place.dreams')

# Only common-interior background cells take part in the evaluation. Camera
# offsets and directions are evaluation labels. No inference code reads them.
DELTA=np.array([[0,0],[-1,0],[0,-1],[0,1],[1,0]])
R,C=np.indices((7,9))
INTERIOR=np.flatnonzero((R>0)&(R<6)&(C>0)&(C<8)&(np.abs(R-3)+np.abs(C-4)>1))

def shifts(before,after):
    # Same current cells under every candidate. Remove additive lighting offsets.
    ref=after[...,INTERIOR,:]
    scores=[]
    for r,c in DELTA:
        old=before[...,INTERIOR+r*9+c,:]
        err=old-ref
        err=err-err.mean(-2,keepdims=True)
        scores.append(err.square().mean((-1,-2)))
    return torch.stack(scores,-1).cpu().numpy()

@torch.no_grad()
def main(mode,seed):
    torch.set_num_threads(2);dev=torch.device('cuda')
    cfg,m,ref=E.model_for(mode,seed);reader=E.fit(m,cfg,f'{mode}_{seed}')
    eye=dream.load(PARENT/f'train_{mode}_{seed}_96_16/eye.pt');eye.update({k:eye[k].cuda() for k in ('mean','std')})
    head=GR.LookHead(2*m.denoiser.W).cuda().eval();head.load_state_dict(eye['candidate'])
    items=json.load(open(PARENT/'panels.json'))['panels']['ordinary']['items'][:32]
    games={e.key:e for e in D.load_split(cfg)['dev']}
    streams={'ridge':M.PlaceStream,'mub_min':dream.CodedStream}
    rows=[]
    for start in range(0,len(items),4):
        chosen=items[start:start+4];n=len(chosen);eps=[games[j['key']] for j in chosen]
        warm=128;L=warm+32
        fixes=D.fixation_prior(np.random.default_rng(13771+start),(n,L))
        recs=[[(i,i+1,t,*fixes[i,t]) for t in range(L)] for i in range(n)]
        data=T.tensors(D.gather(eps,recs,sensor=cfg['memory']['sensor']),dev)
        base=dream.prefix(m,cfg,data,warm,streams[mode],32271+start)
        with T.autocast(dev,cfg):
            percept=m.perception(data['frames'][:,warm-1:],data['fixation'][:,warm-1:])
        real=percept.p.float();rv=percept.v.float()
        def logit(p,v):
            B,L=p.shape[:2]
            return reader(p.reshape(B*L,81,-1),v.reshape(B*L,-1)).reshape(B,L,63,-1)
        label=logit(real,rv)
        truth=(data['position'][:,warm:]-data['position'][:,warm-1:-1]).cpu().numpy()
        real_a=shifts(real[:,:-1],real[:,1:]);real_b=shifts(label[:,:-1],label[:,1:])
        raw=data['frames'][:,warm-1:].float().reshape(n,33,9,7,9,7,3).transpose(3,4).reshape(n,33,81,147)
        real_c=shifts(raw[:,:-1],raw[:,1:])
        def keep_scores(a,b,kind,draw,third=None):
            for i in range(n):
                for j in range(32):
                    record=dict(ep=chosen[i]['key'],t=warm+j,h=j+1,kind=kind,draw=draw,delta=truth[i,j].tolist(),
                                action=int(data['prev_action'][i,warm+j]),token=a[i,j].tolist(),terrain=b[i,j].tolist())
                    if third is not None:record['pixel']=third[i,j].tolist()
                    rows.append(record)
        keep_scores(real_a,real_b,'real',-1,real_c)
        for kind in ('supplied','held_pose'):
            obsdata=data
            if kind=='held_pose':
                obsdata=dict(data);xy=data['position'].clone();xy[:,warm:]=xy[:,warm-1:warm];obsdata['position']=xy
            for draw in range(2):
                tokens=[];lighting=[]
                native=M.sample
                def capture(*args,**kw):
                    z=native(*args,**kw);parts,fix=z
                    tokens.append(parts[0].float());lighting.append(parts[2].float());return z
                with patch.object(M,'sample',capture):
                    dream.trial(m,cfg,ref,obsdata,warm,base,32271+start,draw,False,True,eye,head)
                z=torch.cat([real[:,:1],*tokens],1);v=torch.cat([rv[:,:1],*lighting],1)
                pred=logit(z,v)
                keep_scores(shifts(z[:,:-1],z[:,1:]),shifts(pred[:,:-1],pred[:,1:]),kind,draw)
        print(mode,start+n,flush=True)
    (OUT/f'dream_camera_{mode}_{seed}.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
