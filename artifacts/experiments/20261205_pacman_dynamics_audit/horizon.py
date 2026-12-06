"""Compare native rollouts with real-history refresh at the same endpoints."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from . import corpus as C

R=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
OUT=Path(__file__).resolve().parent/"run"
DEV=R.DEV


def panel(cfg):
    eps=D.load_split(cfg)["dev"]
    z=np.load(C.TAPE/"positions_v2.npz")
    off=np.r_[0,np.cumsum(z["lengths"])]
    ids={k:i for i,k in enumerate(z["keys"])}
    actual=np.load(R.OUT/"rollouts.npz")["starts_open"]
    rng=np.random.default_rng(120824)
    picked=[]
    for j in rng.permutation(len(actual)):
        e,s=map(int,actual[j])
        i=ids[eps[e].key]
        pos=z["pos"][off[i]:off[i+1]][s:s+10]
        if np.isfinite(pos).all():
            picked.append((e,s,pos.copy()))
        if len(picked)==48:
            break
    assert len(picked)==48
    return eps,picked


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    tracker=R.Tracker().to(DEV).eval()
    tracker.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    eps,sites=panel(cfg)
    results=[]
    for i,(e,s,pos) in enumerate(sites):
        st=list(range(s,s+10))
        _,warm=R.game_pass(model,cfg,eps,e,np.random.default_rng(120827+i),st)
        a=D.episode_fields(eps[e])["actions_taken"].numpy()
        states=[(*warm[t],int(a[t-1])) for t in st]
        recorded=a[s:s+10][None]
        empty=np.zeros_like(recorded)
        seed=120954+i
        contiguous,zero=[R.rollout(model,cfg,states[:1],act,4,seed)[0][0] for act in (recorded,empty)]
        factual,ablation=[R.rollout(model,cfg,ws,np.zeros((len(ws),1),np.int64),4,seed+1)[0][:,0]
                          for ws in (states,[(*state[:5],0) for state in states])]
        tok=np.stack((contiguous,zero,factual,ablation))
        pred=tracker.read(torch.as_tensor(tok.reshape(-1,81,16),device=DEV,dtype=torch.float32))[0]
        pred=pred.reshape(4,10,2).cpu().numpy()
        err=R.gap(pred,pos[None])
        results.append(err)
        if (i+1)%8==0:
            print(i+1,"starts",flush=True)
    err=np.asarray(results)
    hit=(err<=8)
    names=("recorded","zero_after_start","refreshed","refreshed_no_direct_key")
    out={}
    for j,n in enumerate(names):
        out[n]=dict(hit=hit[:,j].mean(0).tolist(),absent=(~np.isfinite(err[:,j])).mean(0).tolist(),
                    median_px=np.nanmedian(err[:,j],0).tolist())
    r=np.random.default_rng(120829).integers(len(err),size=(4096,len(err)))
    for j,k in ((0,1),(2,3),(2,0)):
        d=hit[:,j].astype(float)-hit[:,k]
        out[f"{names[j]}-vs-{names[k]}"]=dict(mean=d.mean(0).tolist(),
                                             interval=np.quantile(d[r].mean(1),[.025,.975],axis=0).T.tolist())
    np.savez(OUT/"horizon_rows.npz",errors=err,sources=np.array([[e,s] for e,s,_ in sites]))
    (OUT/"horizon.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out)[:700],flush=True)


if __name__=="__main__":
    main()
