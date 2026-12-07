"""Test actual sampled glimpse tokens and denoiser activations on Pac-Man and Blinky."""
import importlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from saccade import data as D

from .audit import RUN, STUDY

P=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.proposals")
V2={"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}


def choose(episodes, split, limit):
    f=STUDY.DEMO.FULL_READER
    z=np.load(f.with_name(f"tokens_{split}.npz")); offsets=z["offsets"]; pos=z["pos"]
    ghost=np.load(f.with_name("ghost_labels_fit.npz" if split=="train" else "ghost_labels_dev.npz"))
    labels, indices=ghost["named"],ghost["episodes"]
    rng=np.random.default_rng(819 if split=="train" else 980)
    hits,far=[],[]; base=0
    for i in indices:
        lo,hi=offsets[i:i+2]; n=hi-lo; xy=pos[lo:hi]; red=labels[base:base+n,0]; base+=n
        assert n==episodes[i].T+1
        ph=np.asarray(D.episode_fields(episodes[i])["game_state"])
        d=np.linalg.norm(xy-red,axis=-1)
        eligible=(ph==0)&(np.arange(n)>=48)&(np.arange(n)<n-1)
        for target,pool in ((eligible&(d>=6)&(d<=44),hits),(eligible&(d>44),far)):
            for t in rng.permutation(np.flatnonzero(target))[:max(3,limit//32)]:
                pool.append((int(i),int(t),xy[t].tolist(),red[t].tolist(),float(d[t])))
    assert base==len(labels)
    jobs=[hits[i] for i in rng.permutation(len(hits))[:3*limit//4]]
    jobs.extend(far[i] for i in rng.permutation(len(far))[:limit-len(jobs)])
    return jobs


@torch.inference_mode()
def collect(model,cfg,eps,reader,rows):
    output={key:[] for key in ("p","h","g","gh","cell","truth","near")}
    for k,(i,t,player,red,d) in enumerate(rows):
        world=P.Session(model,cfg,eps,SimpleNamespace(episode=i,prefix=t,seed=70381+9*i+37*t),reader,1)
        pos=player if k%2 else red
        fix=np.clip(np.floor(np.asarray(pos)[::-1]/32),1,7).astype("int64").reshape(1,1,2)
        def observe(p,h,g,gh,fix):
            row,col=fix.cpu().numpy()
            cells=[r*9+c for r in range(row-1,row+2) for c in range(col-1,col+2)]
            for name,x in (("p",p[cells]),("h",h[cells]),("g",g),("gh",gh)):
                output[name].append(x.detach().cpu().float())
            output["cell"].append(torch.as_tensor(cells))
            output["truth"].append(torch.tensor([player,red]))
            output["near"].append(torch.tensor(d<=44))
        world.proposals.observe_glimpse=observe
        key=int(D.episode_fields(eps[i])["actions_taken"][t-1])
        with patch.object(D,"fixation_prior",lambda *_:fix.copy()):
            world.advance(key)
        if (k+1)%20==0:
            print(len(rows),k+1,flush=True)
    return {k:torch.stack(v) for k,v in output.items()}


class Head(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer("mean",x.mean((0,1)))
        self.register_buffer("std",x.std((0,1)).clamp_min(.0001))
        self.net=nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,6))

    def forward(self,x):
        y=self.net(((x-self.mean)/self.std).clamp(-8,8)).reshape(*x.shape[:2],2,3)
        return y[...,0],y[...,1:].sigmoid()


def target(tape):
    px=tape["truth"]; valid=px[...,0].isfinite()
    row,pix=(px.nan_to_num()/32).floor(),px.nan_to_num()/32
    cell=(9*row[...,1]+row[...,0]).long()
    match=(tape["cell"][...,None]==cell[:,None])&valid[:,None]
    return match,pix-row


def fit(net,x,tape,seed):
    torch.manual_seed(seed)
    match,offset=target(tape)
    w=(~match).sum((0,1))/match.sum((0,1)).clamp_min(1)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(450):
        idx=torch.randint(len(x),(32,))
        logits,d=net(x[idx])
        mask=match[idx]
        loss=nn.functional.binary_cross_entropy_with_logits(logits,mask.float(),pos_weight=w)
        err=(d-offset[idx,None]).abs().sum(-1)
        loss=loss+(err*mask).sum()/mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


@torch.inference_mode()
def metrics(logits,off,data):
    included,_=target(data); choosing=logits.argmax(1)
    u=off.gather(1,choosing[:,None,:,None].expand(-1,1,-1,2)).squeeze(1)
    where=data["cell"].gather(1,choosing)
    xy=(torch.stack((where%9,where//9),-1)+u)*32
    near=data["near"]
    out={}
    for name,use in (("all",torch.ones_like(near)),("near_red",near)):
        label=included[use].flatten(0,1)
        q=logits[use].flatten(0,1)
        ranked=label.gather(0,q.argsort(dim=0,descending=True))
        ap=(ranked*ranked.cumsum(0)/torch.arange(1,len(ranked)+1)[:,None]).sum(0)/label.sum(0).clamp_min(1)
        available=included[use].any(1)
        right=(xy[use]-data["truth"][use]).norm(dim=-1)<=8
        out[name]=dict(n=available.sum(0).tolist(),ap=ap.tolist(),within8=(right&available).sum(0).tolist())
    return out


def main():
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    if not all((RUN/f"fine-{k}.pt").exists() for k in ("train","dev")):
        model,cfg=STUDY.DEMO.AUDIT.V4.load(STUDY.DEMO.STOP,torch.device("cuda"))
        splits=D.load_split(V2)
        reader=P.PLAY.load_reader(STUDY.DEMO.FULL_READER)
    sets=[]
    for key,n in (("train",176),("dev",96)):
        path=RUN/f"fine-{key}.pt"
        if path.exists():
            tape=torch.load(path,weights_only=True)
        else:
            tape=collect(model,cfg,splits[key],reader,choose(splits[key],key,n))
            torch.save(tape,path)
        sets.append(tape)
    tr,dv=sets
    result={"train":len(tr["p"]),"dev":len(dv["p"])}
    for title,fields in (("periphery",("p",)),("physical",("p","h")),("plus_glimpse",("p","h","g")),
                         ("plus_fine_hidden",("p","h","g","gh"))):
        z,x=(torch.cat([data[k] for k in fields],-1) for data in sets)
        fitted=[]; models=[]
        for seed in (901,902,903):
            torch.manual_seed(seed)
            net=Head(z); fit(net,z,tr,seed)
            with torch.no_grad():
                fit_result=metrics(*net(x),dv)
            fitted.append(fit_result)
            models.append(net.state_dict())
        result[title]=fitted
        if title=="plus_fine_hidden":
            torch.save(dict(width=z.shape[-1],models=models),RUN/"fine-head.pt")
        print(title,fitted,flush=True)
    (RUN/"fine-comparison.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
