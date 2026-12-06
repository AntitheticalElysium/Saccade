"""Isolate reward-readout overwrite under shared visual updates."""
import copy
import importlib
import json

import numpy as np
import torch
from torch import nn

L=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.live")
V,R,D,DEV,OUT=L.V,L.R,L.D,L.DEV,L.OUT


class Split(nn.Module):
    """Compose two independently fitted regressors with the same normalization."""
    def __init__(self,reward,visual):
        super().__init__()
        self.reward=reward
        self.visual=visual

    def forward(self,x):
        return torch.stack((self.reward(x)[...,0],self.visual(x)[...,1]),-1)


def heads_from_state(path):
    return L.load_head(path)


def broad(head):
    t=np.load(L.B.OUT/"train.npz")
    features=np.load(D.OUT/"d8_empty_train.npy",mmap_mode="r")
    gen=np.random.default_rng(121622)
    w=np.stack([gen.permutation(49)[:4] for _ in range(len(features))])
    r=np.arange(len(features))[:,None]
    return tuple(torch.from_numpy(a.copy()) for a in
                 (features[:,:,:len(head.mean)],features[r,w,:len(head.mean)],
                  t["value"][:,:,0],t["value"][r,w,1]))


def train(h,fresh,archive,signals):
    gen=np.random.default_rng(121623)
    r=[z.to(DEV).float() for z in fresh]
    a=[z.to(DEV).float() for z in archive]
    centre=lambda x:x-x.mean(1,keepdim=True)
    for data in (r,a):
        data[0]=(data[0]-h.mean)/h.std
        data[1]=(data[1]-h.mean)/h.std
        data[2]=centre(data[2])/h.scale[0]
        data[3]=centre(data[3])/h.scale[1]
    h.opt=torch.optim.AdamW(h.net.parameters(),lr=2e-4,weight_decay=.05)
    for _ in range(208):
        ff=gen.integers(len(r[0]),size=16)
        aa=gen.integers(len(a[0]),size=16)
        parts=[]
        for s in signals:
            features=torch.cat((r[s][ff],a[s][aa]))
            truth=torch.cat((r[s+2][ff],a[s+2][aa]))
            parts.append((centre(h.net(features)[...,s])-truth).square().mean())
        h.opt.zero_grad(set_to_none=True)
        (sum(parts)/len(parts)).backward()
        torch.nn.utils.clip_grad_norm_(h.net.parameters(),1,error_if_nonfinite=True)
        h.opt.step()


def fresh_sites(cfg):
    rng=np.random.default_rng(121624)
    tr=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    ix=np.random.default_rng(120396).permutation(len(tr))
    episodes,starts,neg=[],[],0
    for i in ix[300:]:
        ep=tr[i]
        if len(episodes)<40:
            rew=R.D.episode_fields(ep)["rewards"].numpy()
            stop=min(200,len(rew))
            q=np.flatnonzero((rew[:stop]<R.RISK)&(np.arange(stop)>=40))
            if not len(q):
                continue
            s=int(rng.choice(q))-int(rng.integers(12,28))
            neg+=1
        else:
            s=int(rng.integers(24,140))
        episodes.append(ep)
        starts.append(s)
        if len(episodes)==80:
            break
    return episodes,np.array(starts),neg


def holdout(cfg):
    used=set(map(tuple,np.load(OUT/"final_rows.npz")["sources"]))
    eps=R.D.load_split(cfg)["final"]
    rng=np.random.default_rng(121632)
    natural,st,event,ts=[],[],[],[]
    for i in rng.permutation(len(eps)):
        ep=eps[i]
        if R.episode_id(ep) in used or ep.T<246:
            continue
        if len(natural)<64:
            natural.append(ep)
            st.append(int(rng.integers(16,112)))
            continue
        rew=R.D.episode_fields(ep)["rewards"].numpy()
        q=np.flatnonzero(rew[48:min(236,ep.T-10)]<R.RISK)+48
        if len(q):
            event.append(ep)
            ts.append(int(rng.choice(q)))
        if len(event)==144:
            break
    assert len(event)>=100
    yield "natural",natural,np.array(st),np.full(len(natural),-1),64
    t=np.array(ts)
    yield "event",event,t-24,t,32


@torch.no_grad()
def evaluate(model,cfg,teacher,heads,names,panels=holdout,stem="split"):
    out={}
    for tag,eps,start,anchor,n in panels(cfg):
        slices=[]
        for i in range(0,len(eps),6):
            ii=np.arange(i,min(i+6,len(eps)))
            ctrl=V.Policy(model,heads,[.8]*len(heads),121641+i,False)
            z=R.run_batch(model,cfg,teacher,{},eps,ii,start[ii],anchor[ii],n,
                          ("uniform",)*len(heads),None,False,tiles=True,policy_state=ctrl,score_predictions=tag=="natural")
            slices.append(z)
        result={k:np.concatenate([p[k] for p in slices]) for k in slices[0]}
        result["names"]=np.array(names)
        result["source"]=np.array([R.episode_id(ep) for ep in eps])
        out[tag]={}
        ref=names.index("original")
        rnd=np.random.default_rng(121657).integers(len(eps),size=(4096,len(eps)))
        for j,name in enumerate(names):
            def stats(y):
                b=np.nanmean(y[rnd],axis=1)
                return [float(np.nanmean(y)),*np.quantile(b,[.025,.975]).tolist()]
            if tag=="event":
                o=-result["reward_nll"][:,24,:]
                val=stats(o[:,j]-o[:,ref])
            else:
                o=result["visual"]
                actual=np.nanmean((o[:,:,j]-o[:,:,ref]).reshape(len(eps),-1),axis=1)
                val=stats(actual)
            out[tag][name]=val
        np.savez(OUT/f"{stem}_{tag}_rows.npz",**result)
        (OUT/f"{stem}.json").write_text(json.dumps(out,indent=2)+"\n")
        print(tag,out[tag],flush=True)


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    base=heads_from_state(OUT/"head_49_49_120501.pt")
    old=heads_from_state(L.B.OUT/"head_120501.pt")
    eps,starts,rare=fresh_sites(cfg)
    labels=L.collect(model,cfg,teacher,eps,starts,[base],[.8],(True,),121638)[0]
    print("fresh labels",len(labels[0]),"clips selected around a negative outcome",rare,flush=True)
    archive=broad(base)
    joint,reward,visual=[copy.deepcopy(base) for _ in range(3)]
    for name,h,signals in (("joint",joint,(0,1)),("reward",reward,(0,)),("visual",visual,(1,))):
        train(h,labels,archive,signals)
        print(name,"trained",flush=True)
    split=copy.copy(base)
    split.net=Split(reward.net,visual.net)
    anchored=copy.copy(base)
    anchored.net=Split(base.net,visual.net)
    names=["original","bootstrap","joint","split","visual_shared","reward_anchored"]
    evaluate(model,cfg,teacher,[old,base,joint,split,visual,anchored],names)


if __name__=="__main__":
    main()
