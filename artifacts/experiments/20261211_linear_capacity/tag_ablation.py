"""Repeat only the stable-tag change on the old posterior-read implementation."""
import json
import numpy as np
import torch
from saccade import data as D, train as T
from .packed_dreams import branch, PackedStream
from .route_tags import enable
from .panel import OUT,OLD,load_world

def main():
    torch.set_num_threads(2);dev=torch.device("cuda")
    cfg,world=load_world(OLD/'seed2/native/weights.pt');enable(world.denoiser.place)
    names=json.load(open(OUT/'confirmation_native.json'))['episode_keys']
    by={e.key:e for e in D.load_split(cfg)['dev']};eps=[by[k] for k in names]
    old=json.load(open(OUT/'dream_stable-direct_confirmation.json'));assert names==old['episodes']
    rbase=old['raw']['ridge'];fix=D.fixation_prior(np.random.default_rng(72605),(len(eps),1024))
    data=[]
    for left in range(0,len(eps),4):
        c=T.tensors(D.gather(eps,[[(left+i,i+1,t,*fix[left+i,t]) for t in range(1024)] for i in range(4)],sensor=cfg['memory']['sensor']),dev)
        row,dt=branch(world,cfg,c,992,PackedStream,74039+left*37);data.append(row);print(left+4,flush=True)
    ix=np.random.default_rng(63095).integers(len(eps),size=(5000,len(eps)));out={}
    for k in data[0]:
        a=np.array(rbase[k]).mean(1);b=np.concatenate([r[k] for r in data]).mean(1)
        fn=(lambda x,y:y-x) if k=='reward' else (lambda x,y:100*(y/x-1))
        out[k]=[float(fn(a.mean(),b.mean())),*np.quantile(fn(a[ix].mean(1),b[ix].mean(1)),[.025,.975]).tolist()]
    print(out,flush=True);(OUT/'tag_only_confirmation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
