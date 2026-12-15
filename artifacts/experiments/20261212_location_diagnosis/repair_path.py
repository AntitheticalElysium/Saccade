"""Causal pose trajectory from a flagged outage, before seeing the frame being predicted."""
import hashlib,json
from importlib import import_module
from unittest.mock import patch
import numpy as np
import torch
from saccade import data as D,train as T,model as M
from .crossed import OUT,PARENT,E
from .observed_correction import track

@torch.no_grad()
def build():
    torch.set_num_threads(2);A=import_module('artifacts.experiments.20261124_learned_location.location')
    P=import_module('artifacts.experiments.20261125_place_memory.place');parts=A.load(A.RUN/'location_v9.pt');head=P.load()['motion']
    ck=torch.load(P.S2.P15,map_location='cpu',weights_only=False,mmap=True)
    encoder=M.Perception(ck['cfg']).eval()
    encoder.load_state_dict({k.removeprefix('perception.'):v for k,v in ck['model'].items() if k.startswith('perception.')})
    cfg=T.load_cfg();items=json.load(open(PARENT/'panels.json'))['panels']['replicate']['items'];eps={e.key:e for e in D.load_split(cfg)['monitor']}
    paths={};rows=[]
    for item in items:
        e=eps[item['key']];n=item['length'];fr=D.RP.episode_fields(e.shard,e.slot);xy=D.position(cfg['memory']['sensor'],e,np.arange(n));rawdelta=np.diff(xy,axis=0,prepend=xy[:1]);delta=rawdelta.copy()
        key=int(hashlib.sha256(e.key.encode()).hexdigest()[:8],16);missing=np.random.default_rng(key).random(n)<.10;missing[0]=False
        pri=delta.copy();post=delta.copy();used_total=0
        for ix in np.array_split(np.flatnonzero(missing),max(1,int(np.ceil(missing.sum()/128)))):
            x=torch.tensor(ix)
            prev,pv=encoder.periphery(fr['observations'][x-1]);nxt,nv=encoder.periphery(fr['observations'][x])
            mode,match,use=track(A,parts,head,prev,pv,nxt,nv,fr['actions_taken'][x-1].long())
            pri[ix]=mode.round().long().numpy();post[ix]=torch.where(use[:,None],match,mode).round().long().numpy();used_total+=int(use.sum())
        # Forecast at t sees observations only through t-1. Binding uses that same
        # forecast address. A correction observed at t affects the next query.
        for k,steps in [('prior',pri),('observed',post)]:
            pursuit=steps.cumsum(0)-steps+pri
            paths[k+'_'+e.key]=pursuit;rows.append(dict(ep=e.key,mode=k,masked=int(missing.sum()),step_errors=int((steps!=delta).any(1).sum()),
                    pass_count=used_total,at_true=int((pursuit==xy).all(1).sum()),n=n,end_l1=int(abs(pursuit[-1]-xy[-1]).sum())))
    (OUT/'repair_poses.json').write_text(json.dumps(rows,indent=1)+'\n')
    np.savez_compressed(OUT/'repair_poses.npz',**paths)
    print('built',len(items),'episodes')

def evaluate(mode,seed,policy):
    root=OUT/f'repair-{mode}-{seed}-{policy}';root.mkdir(exist_ok=True)
    (root/'panels.json').write_text((PARENT/'panels.json').read_text());original=E.model_for
    def model(*args):
        with patch.object(E,'OUT',PARENT):return original(*args)
    with np.load(OUT/'repair_poses.npz') as data,patch.object(E,'model_for',model),patch.object(E,'OUT',root),patch.object(E,'distorted',lambda p,key:data[policy+'_'+key]):
        E.evaluate(mode,seed,'replicate',True)

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:build()
    else:evaluate(sys.argv[1],int(sys.argv[2]),sys.argv[3])
