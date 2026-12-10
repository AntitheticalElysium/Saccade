"""Cross-fit only the existing output matrix on frozen exact-pair inputs."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def to_batch(path):
    bank=dict(np.load(path))
    labels=sorted(k[:-9] for k in bank if k.endswith('_features'))
    features=[];truth=[];episodes=[];cohorts=[]
    for tag in labels:
        h=bank[tag+'_features'].astype(np.float64)
        if h.ndim==4:h=h[:,:,None]
        y=bank[tag+'_targets'].astype(np.float64)
        groups=bank[tag+'_episode']
        features.append(h);truth.append(y);episodes.extend(groups);cohorts.extend([tag]*len(y))
    return np.concatenate(features),np.concatenate(truth),np.asarray(episodes),np.asarray(cohorts),bank['weight'],bank['bias']


def accum(gram,rhs,h,r,w=None):
    H=h.reshape(-1,h.shape[-1]);R=r.reshape(-1,r.shape[-1])
    if w is None:
        gram+=H.T@H;rhs+=H.T@R
    else:
        weights=np.broadcast_to(w,h.shape[:-1]).reshape(-1,1)
        gram+=H.T@(weights*H);rhs+=H.T@(weights*R)


def fit(features,y,base,scheme):
    h=features
    r=y[:,:,None]-base
    w=np.linalg.norm(y[:,1]-y[:,0],axis=-1)
    w=np.divide(w,w.mean(1,keepdims=True),out=np.zeros_like(w),where=w.mean(1,keepdims=True)>1e-8)
    width=h.shape[-1]
    geom=np.zeros((width,width));rhs=np.zeros((width,r.shape[-1]))
    if scheme=='absolute_weight':accum(geom,rhs,h,r,(1+w[:,None,None,:])*.5)
    else:accum(geom,rhs,h,r)
    if scheme in ('paired','paired_weight'):
        mask=None if scheme=='paired' else w[:,None,:]
        accum(geom,rhs,h[:,1]-h[:,0],r[:,1]-r[:,0],mask)
    scale=(h*h).mean()*np.prod(h.shape[:-1])
    return np.linalg.solve(geom+.01*max(1e-6,scale)*np.eye(width),rhs)


def metrics(y,yhat):
    delta=y[1]-y[0]; change=np.linalg.norm(delta,axis=-1); peak=change.max()
    if peak<=1e-7:return None
    moving=change>=.25*peak;stable=change<.05*peak
    wanted=y[:,None,:,:]
    absolute=(yhat-wanted)**2
    differential=(yhat[1]-yhat[0]-delta)**2
    wrong=(yhat-wanted[::-1])**2
    along=((yhat[1]-yhat[0])*delta)[:,moving].sum(-1).sum(-1)/(delta[moving]**2).sum()
    association=absolute[:,:,moving].sum((-1,-2))<wrong[:,:,moving].sum((-1,-2))
    return {'pair_assignment':float(association.all(0).mean()),'effect_projection':float(along.mean()),
            'effect_error':float(np.sqrt(differential[:,moving].sum((-1,-2)).mean()/(delta[moving]**2).sum())),
            'branch_error':float(np.sqrt(absolute[:,:,moving].mean())),
            'quiet_error':float(np.sqrt(absolute[:,:,stable].mean())) if stable.any() else None}


def compare(path):
    h,y,ep,cohort,w,b=to_batch(path)
    base=h@w.T+b
    h=np.concatenate((h,np.ones_like(h[...,:1])),axis=-1)
    arms={'native':base.copy(),'uniform':base.copy(),'absolute_weight':base.copy(),'paired':base.copy(),'paired_weight':base.copy()}
    owners=np.unique(ep)
    for test_group in np.array_split(np.random.default_rng(30366).permutation(owners),4):
        test=np.isin(ep,test_group)
        for mode in arms:
            if mode!='native':
                update=fit(h[~test],y[~test],base[~test],mode)
                arms[mode][test]=base[test]+h[test]@update
    report=defaultdict(dict)
    for label in dict.fromkeys(cohort):
        for mode in arms:
            values=[metrics(y[i],arms[mode][i]) for i in np.flatnonzero(cohort==label)]
            values=[v for v in values if v is not None]
            report[label][mode]={k:float(np.mean([v[k] for v in values if v[k] is not None]))
                                 for k in values[0] if any(v[k] is not None for v in values)}
    return report


def main():
    output={domain:compare(HERE/'run'/f'{domain}_head_bank.npz') for domain in ('craftax','pacman')}
    (HERE/'run/head_screen.json').write_text(json.dumps(output,indent=2)+'\n')
    for domain,c in output.items():
        for k,a in c.items():
            print(domain,k,{arm:[round(v[m],3) for m in ('pair_assignment','effect_error','quiet_error')]
                            for arm,v in a.items()},flush=True)


if __name__=='__main__':main()
