"""Held-out signal in causal action labels at different frame spacings."""
import collections
import json
from pathlib import Path

import numpy as np

from saccade import data as D

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
TAPE=HERE.parent/"20261204_pacman_corpus_v2"/"run"


def delta(u,v):
    d=u-v
    d[...,0]=(d[...,0]+112)%224-112
    return d


def direction(d,k):
    x,y=d.T
    axis=np.abs(x)>=np.abs(y)
    out=np.where(axis,np.where(x>0,4,2),np.where(y>0,3,1))
    largest=np.maximum(np.abs(x),np.abs(y))
    out[largest<.45*k]=0
    out[(~np.isfinite(d).all(1))|(largest>7*k)]=-1
    return out


def table(context,target,train,test):
    max_context=int(context.max())+1
    counts=np.bincount(context[train]*5+target[train],minlength=max_context*5).reshape(-1,5)
    counts=counts[context[test]]+.5
    return -np.log2(counts[np.arange(len(counts)),target[test]]/counts.sum(1))


def rows(corpus,scale):
    cfg={"data":{"corpus":f"artifacts/pacman_{corpus}","monitor_fraction":.05}}
    split=D.load_split(cfg)
    ep_map={e.key:(e,k) for k,es in split.items() for e in es}
    z=np.load(TAPE/f"positions_{corpus}.npz")
    ends=np.r_[0,np.cumsum(z["lengths"])]
    pos=z["pos"]
    keep=[]
    cmd=collections.Counter()
    players=collections.Counter()
    for i,key in enumerate(z["keys"]):
        ep,splitname=ep_map[str(key)]
        fld=D.episode_fields(ep)
        p=pos[ends[i]:ends[i+1]].copy()
        a=fld["actions_taken"].numpy()
        st=fld["game_state"].numpy()
        k=fld["job"]["k"]*scale
        t=np.arange(scale,len(a)-scale-1,scale)
        before=direction(delta(p[t],p[t-scale]),k)
        after=direction(delta(p[t+scale],p[t]),k)
        seq=a[t[:,None]+np.arange(scale)]
        spans=st[t[:,None]+np.arange(scale+1)]
        ok=(spans==0).all(1)&(before>=0)&(after>=0)
        t,before,after,seq=t[ok],before[ok],after[ok],seq[ok]
        tile=((p[t,0]//8).astype(int)%40)*40+(p[t,1]//8).astype(int)%40
        context=tile*5+before
        hold=(seq==seq[:,:1]).all(1)
        corpus_seq=(seq*5**np.arange(scale)[None]).sum(1)
        cohort=1 if splitname=="dev" else (2 if splitname=="final" else 0)
        keep.append(np.stack((context,after,seq[:,0],seq[:,-1],a[t-1],
                              a[t+scale],hold,np.full(len(t),cohort),i+np.zeros_like(t),
                              corpus_seq, (seq[:,0]!=a[t-1])),1))
        cmd.update(map(int,seq[:,0]))
        players.update({fld["job"]["player"]:len(t)})
    v=np.concatenate(keep)
    c,y,first,last,prior,future,hold,dev,episode,seq,change=v.T
    tr=dev==0
    te=dev==1
    smooth=table(c,y,tr,te)
    aug=table(c*5+prior,y,tr,te)
    base={a:float(np.mean(smooth-table(c*5+k,y,tr,te)))
          for a,k in (("first",first),("last",last),("previous",prior),("future_diagnostic",future))}
    inc=aug-table((c*5+prior)*5+first,y,tr,te)
    if scale>1:
        base["sequence"]=float(np.mean(smooth-table(c*5**scale+seq,y,tr,te)))
    support=np.bincount(5*c[tr]+first[tr],minlength=5*(c.max()+1)).reshape(-1,5)
    counts=support[c[te]]
    share=counts/np.maximum(counts.sum(1,keepdims=True),1)
    common=((counts>=32)&(share>=.05)).sum(1)
    turn=((y[te]>0)&(c[te]%5>0)&(y[te]!=c[te]%5))
    support_summary={}
    for name,mask in (("all",np.ones(te.sum(),bool)),("direction_turn",turn)):
        support_summary[name]=dict(n=int(mask.sum()),one_or_zero_common=float((common[mask]<=1).mean()),
                                   at_least_three_common=float((common[mask]>=3).mean()),
                                   logged_key_lt_32=float((counts[np.arange(len(counts)),first[te]][mask]<32).mean()))
    o=dict(count=len(v),heldout=int(te.sum()),actions=dict(cmd),players=dict(players),
           held_within=float(hold.mean()),changed_at_start=float(change.mean()),
           nonzero_key=float((first!=0).mean()),turn_or_stop=float((y!=c%5).mean()),
           direction_turn=float(((y>0)&(c%5>0)&(y!=c%5)).mean()),
           action_gain_bits=base,gain_beyond_previous=float(inc.mean()),
           gain_changing_key=float(inc[change[te].astype(bool)].mean()),key_support=support_summary)
    return o


def craftax():
    from saccade import train as TR

    cfg=TR.load_cfg()
    split=D.load_split(cfg)
    meta,pos=D._sensor(cfg["memory"]["sensor"])
    grouped=[]
    for tag in ("train","dev"):
        rows=[]
        for e in split[tag]:
            offset=meta[e.shard,e.slot]
            p=pos[offset:offset+e.T+1]
            key=D.episode_fields(e)["actions_taken"].numpy()
            # Sensor coordinates are (row, column). Match the same movement
            # categories as the video corpus, including stationary.
            move=direction(np.diff(p[:,::-1],axis=0),1)
            t=np.arange(1,len(key))
            ok=(move[t]>=0)&(move[t-1]>=0)
            t=t[ok]
            c=(p[t,0]*64+p[t,1])*5+move[t-1]
            rows.append(np.stack((c,move[t],key[t],key[t-1]),1))
        grouped.append(np.concatenate(rows))
    x=np.concatenate(grouped)
    c,y,key,previous=x.T
    train=np.arange(len(x))<len(grouped[0])
    dev=~train
    n=cfg["data"]["actions"]
    direct=table(c,y,train,dev)-table(c*n+key,y,train,dev)
    incremental=table(c*n+previous,y,train,dev)-table((c*n+previous)*n+key,y,train,dev)
    return dict(count=len(x),heldout=int(dev.sum()),changed_at_start=float((key!=previous).mean()),
                action_gain_bits=float(direct.mean()),gain_beyond_previous=float(incremental.mean()))


if __name__=="__main__":
    out={}
    for c,spacing in (("v1",1),("v1",3),("v2",1),("v2",2)):
        z=rows(c,spacing)
        name=f"{c}_x{spacing}"
        out[name]=z
        print(name,z,flush=True)
        (OUT/"corpus.json").write_text(json.dumps(out,indent=2)+"\n")
    out["craftax_movement"]=craftax()
    print(out["craftax_movement"],flush=True)
    (OUT/"corpus.json").write_text(json.dumps(out,indent=2)+"\n")
