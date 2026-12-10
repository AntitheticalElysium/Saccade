"""Diagnostic adaptation of the original percept map's fine columns."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.danger")
R = D.R
OUT = Path(__file__).resolve().parent/"run"
DEV = torch.device("cuda")


class Probe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def load(split):
    tape,z,tgt=D.load(split)
    model,_,_=D.N.E.load("start")
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        fuse=model.belief.spatial_fusion
        p=z["periphery"].to(DEV)[:,None].expand(-1,2,-1,-1)
        l=z["lighting"].to(DEV)[:,None,None].expand(-1,2,9,-1)
        g=z["g"].to(DEV)
        x=R.N.M.out_map(fuse.net(torch.cat((p,g,l),-1)),fuse.clamp).float()
    d={k:v.to(DEV) for k,v in z.items() if k in ("periphery","lighting","predicted","embed")}
    d.update({k:tape[k].to(DEV) for k in ("cells","ep","kind")})
    d.update({k:tgt[k].to(DEV) for k in ("hostile","drop","night","action")})
    d["fused"]=x
    return d


def embed(d, i, delta):
    original=d["embed"][i]
    if delta is None:
        return original
    f=d["fused"][i]
    index=d["cells"][i,None,:,None].expand_as(f)
    source=torch.zeros((*f.shape[:2],81,64),device=DEV).scatter(2,index,f)
    return original+delta(source.flatten(-2))


def feature(d,i,e,which):
    light=d["lighting"][i]
    p=d["periphery"][i]
    old=d["predicted"][i,1]
    coords=d["cells"][i]
    if which=="spatial":
        rc=torch.stack((coords//9/4.-1,coords%9/4.-1), -1)
        base=torch.cat((p,rc,light[:,None].expand(-1,9,-1),old[:,None].expand(-1,9,-1)), -1)
        if e.dim()==3:
            e=e[:,:,None].expand(-1,-1,9,-1)
        return torch.cat((base[:,None].expand(-1,2,-1,-1),e),-1)
    a=F.one_hot(d["action"][i].long(),17).float()
    base=torch.cat((p.flatten(1),light,old,a),-1)
    return torch.cat((base[:,None].expand(-1,2,-1),e),-1)


def loss(d,i,pred,which,rate):
    if which=="spatial":
        truth=d["hostile"][i,None].expand_as(pred)
        valid=(d["cells"][i,None]<63).expand_as(truth)
    else:
        truth=d["drop"][i,None].expand_as(pred)
        valid=torch.ones_like(truth)
    weight=torch.where(truth,.5/rate,.5/(1-rate))
    return (F.binary_cross_entropy_with_logits(pred,truth.float(),reduction="none")*weight)[valid].mean()


def normalizers(d,idx,delta,use_fusion,kind):
    us=[]
    with torch.no_grad():
        for batch in idx.split(128):
            e=d["fused"][batch] if use_fusion else embed(d,batch,delta)
            z=feature(d,batch,e,kind)
            us.append(z.reshape(-1,z.shape[-1]).float().cpu())
    x=torch.cat(us)
    return x.mean(0).to(DEV), x.std(0).clamp_min(.015).to(DEV)


def teach(d,idx,mode,updates):
    delta=nn.Linear(81*64,256,bias=False,device=DEV)
    nn.init.zeros_(delta.weight)
    kinds=("spatial","task") if mode=="joint" else (mode,)
    stats={k:normalizers(d,idx,None,False,k) for k in kinds}
    heads={k:Probe(len(stats[k][0])).to(DEV) for k in kinds}
    rates={"spatial":d["hostile"][idx][d["cells"][idx]<63].float().mean(),
           "task":d["drop"][idx].float().mean()}
    opt=torch.optim.AdamW([dict(params=delta.parameters(),lr=1e-4)]+
                          [dict(params=h.parameters(),lr=.001) for h in heads.values()])
    rng=torch.Generator(device=DEV).manual_seed(120380)
    for j in range(updates):
        i=idx[torch.randint(len(idx),(96,),generator=rng,device=DEV)]
        opt.zero_grad(set_to_none=True)
        e=embed(d,i,delta)
        total=0
        for k in kinds:
            mu,s=stats[k]
            z=feature(d,i,e,k)
            total=total+loss(d,i,heads[k]((z-mu)/s),k,rates[k])
        total.backward()
        torch.nn.utils.clip_grad_norm_([delta.weight],1,error_if_nonfinite=True)
        opt.step()
    return delta.requires_grad_(False)


def read(train,idx,test,delta,kind,updates,use_fusion):
    mu,s=normalizers(train,idx,delta,use_fusion,kind)
    head=Probe(len(mu)).to(DEV)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    rng=torch.Generator(device=DEV).manual_seed(120382)
    rate=(train["hostile"][idx][train["cells"][idx]<63] if kind=="spatial" else train["drop"][idx]).float().mean()
    for _ in range(updates):
        i=idx[torch.randint(len(idx),(128,),generator=rng,device=DEV)]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            e=train["fused"][i] if use_fusion else embed(train,i,delta)
            z=(feature(train,i,e,kind)-mu)/s
        loss(train,i,head(z),kind,rate).backward()
        opt.step()
    with torch.no_grad():
        all_loss=[]
        for i in torch.arange(len(test["ep"]),device=DEV).split(128):
            e=test["fused"][i] if use_fusion else embed(test,i,delta)
            prob=head((feature(test,i,e,kind)-mu)/s)
            y=test["hostile"][i,None] if kind=="spatial" else test["drop"][i,None]
            all_loss.append(F.binary_cross_entropy_with_logits(prob,y.expand_as(prob).float(),reduction="none").cpu())
        logloss=torch.cat(all_loss)
    if kind=="spatial":
        mask=(test["cells"]<63)&test["night"][:,None]
        groups={"occupied":mask & test["hostile"],"empty":mask & ~test["hostile"]}
        ep=test["ep"][:,None].expand(-1,9).reshape(-1).cpu().numpy()
        scores=logloss.transpose(1,2).reshape(-1,2).numpy()
    else:
        groups={"damage":test["drop"],"no_damage":~test["drop"]}
        ep=test["ep"].cpu().numpy()
        scores=logloss.numpy()
    panel=R.P.Panel(ep)
    return {k:panel.paired(*scores.T,v.flatten().cpu().numpy()) for k,v in groups.items()}


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(120383)
    t,v=load("train"),load("dev")
    train_ep=np.random.default_rng(120383).permutation(96)
    a=torch.where(torch.isin(t["ep"],torch.as_tensor(train_ep[:64],device=DEV)))[0]
    b=torch.where(torch.isin(t["ep"],torch.as_tensor(train_ep[64:],device=DEV)))[0]
    out={}
    for mode in ("frozen","spatial","task","joint","local_bound"):
        delta=teach(t,a,mode,440) if mode in ("spatial","task","joint") else None
        out[mode] = {}
        for kind in ("spatial","task"):
            if mode=="local_bound" and kind=="task": continue
            out[mode][kind]=read(t,b,v,delta,kind,340,mode=="local_bound")
        print(mode,json.dumps(out[mode]),flush=True)
    (OUT/"projection.json").write_text(json.dumps(out,indent=2)+"\n")
