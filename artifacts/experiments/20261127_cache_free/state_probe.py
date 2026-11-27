"""Small held-episode ridge diagnostics of observation information in the frozen states."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent/'run'
a=np.load(OUT/'state_probe_bank.npz')
u=np.unique(a['ep'])
test_eps=np.random.default_rng(5123).choice(u,size=len(u)//3,replace=False)
keep=a['same_episode']
test=keep & np.isin(a['ep'],test_eps)
train=keep & ~np.isin(a['ep'],test_eps)
record=a['record'].astype(np.float32)
prev=a['previous_p'].astype(np.float32)


def ridge(x,y,l2):
    x=x.astype(np.float64); y=y.astype(np.float64)
    mean=x.mean(0); scale=x.std(0).clip(1e-5)
    x=(x-mean)/scale
    ym=y.mean(0); y=y-ym
    reg=np.eye(x.shape[-1])*(l2*len(x))
    w=np.linalg.solve(x.T@x+reg,x.T@y)
    return lambda feat: ((feat-mean)/scale)@w+ym


def rec_split(cols):
    # Each projected component of Record is a fixed filter shared by all channels and cells.
    r=record[:, cols]
    y=prev[:,:,cols].transpose(0,2,3,1)
    xtr=r[train].reshape(-1,r.shape[-1]); ytr=y[train].reshape(-1,4)
    f=ridge(xtr,ytr,1e-5)
    v=y[test]; pred=f(r[test])
    ref=((v-y[train].mean(0))**2).mean(axis=(0,1,2))
    return {'mse':((pred-v)**2).mean(axis=(0,1,2)).tolist(),
            'r2_by_age':(1-((pred-v)**2).mean(axis=(0,1,2))/ref).tolist()}


def light(x):
    y=a['previous_v']; pred=ridge(x[train],y[train],.05)(x[test])
    err=((pred-y[test])**2).sum(); ref=((y[test]-y[train].mean(0))**2).sum()
    return float(1-err/ref)

r=record.mean(axis=1).reshape(len(record),-1)
b=a['belief'].astype(np.float32)
res={'train_episodes':int(len(np.unique(a['ep'][train]))),'test_episodes':int(len(np.unique(a['ep'][test]))),
     'train_rows':int(train.sum()),'test_rows':int(test.sum()),'map_record':rec_split(slice(0,63)),
     'hud_record':rec_split(slice(63,81)),'previous_lighting_r2':{'record_pooled':light(r),'mamba':light(b),
     'record_plus_mamba':light(np.concatenate([r,b],axis=-1))}}
(OUT/'state_probe.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
