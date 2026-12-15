"""A second CPU screen with close negatives and an ordinary-output anchor."""
import json
from time import perf_counter

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

from . import refit as R

N=16


def bias(x):
    return np.concatenate([x,np.ones_like(x[...,:1])],-1)


@torch.inference_mode()
def training_banks(model,cfg,episodes):
    roots={k:v[:N] for k,v in R.train_sites(episodes).items()}
    subjects={k:v for k,v in roots.items() if k!='quiet'}
    memory=[];anchor=[]
    for delta in ({'ready':8,'terminal':4},{'ready':1,'terminal':1}):
        bank=R.prepare(model,cfg,episodes,subjects,delta)
        for name,n,warm,actions,y,seed,_ in bank:
            _,h=R.sample(model,cfg,warm,actions,n,seed,features=True)
            r=(y[:,None]-model.denoiser.out[0](h)).detach().numpy()
            memory.append((name,n,y,bias(h.numpy()).astype('float64'),r.astype('float64')))
    for name,n,warm,actions,_,seed,_ in R.prepare(model,cfg,episodes,{'quiet':roots['quiet']}):
        changed=[(a+1+seed%3)%5 for a in actions]
        _,h=R.sample(model,cfg,warm+warm,actions+changed,n,seed,features=True)
        anchor.append(bias(h.numpy()).astype('float64'))
    return roots,memory,anchor


def fit(model,bank,anchor):
    width=model.denoiser.out[0].weight.shape[1]+1
    cols=model.denoiser.out[0].weight.shape[0]
    h=np.concatenate([a.reshape(-1,width) for a in anchor])
    support=sum(np.prod(x.shape[:-1]) for _,_,_,x,_ in bank)
    quiet=(h.T@h)*(2*support/len(h))
    delta={'native':None}
    for name in ('whole_guarded','focus_guarded'):
        gram=quiet.copy();rhs=np.zeros((width,cols))
        for event,n,y,h,r in bank:
            x=h.reshape(-1,width);t=r.reshape(len(x),cols)
            mask=R.weights(event,n,y,'both_focus' if name=='focus_guarded' else 'whole_window')
            # Equal mean weight on both endpoints, with a softer dose than the initial screen.
            w=(.3+.7*mask) if name=='focus_guarded' else mask
            w=np.repeat(w[:,None],h.shape[1],axis=1).reshape(-1,1)
            gram+=x.T@(w*x);rhs+=x.T@(w*t)
        reg=.02*np.trace(gram)/width
        delta[name]=torch.from_numpy(np.linalg.solve(gram+reg*np.eye(width),rhs)).float()
    return delta


def evaluate(model,cfg,reader,episodes,updates):
    roots={k:v[:N] for k,v in R.train_sites(episodes).items() if k!='quiet'}
    measured={}
    for group,offsets in (('near',{'ready':1,'terminal':1}),('early',{'ready':8,'terminal':4})):
        scenes=R.prepare(model,cfg,episodes,roots,offsets)
        measured[group]=R.evaluate(model,cfg,reader,scenes,updates)
    return roots,measured


def main():
    torch.set_num_threads(2)
    reader=StateReader(R.F.READER)
    model,cfg=load_world(R.F.V2,torch.device('cpu'),reader.world_sha256)
    split=D.load_split(cfg)
    started=perf_counter()
    roots,bank,anchor=training_banks(model,cfg,split['train'])
    directions=fit(model,bank,anchor)
    del bank,anchor
    print('trained guarded readouts',round(perf_counter()-started),flush=True)
    held,scores=evaluate(model,cfg,reader,split['final'],directions)
    steering=R.steering(model,cfg,reader,split['dev'],directions)
    result=dict(train=roots,final=held,events=scores,steering=steering)
    (R.HERE/'run/guarded.json').write_text(json.dumps(result,indent=2)+'\n')
    for group,v in scores.items():
        for key,metrics in v.items():
            print(group,key,{k:(sum(a['event']),sum(a['early'])) for k,a in metrics.items()},flush=True)
    print('steering',{k:sum(v) for k,v in steering.items()},flush=True)


if __name__=='__main__':main()
