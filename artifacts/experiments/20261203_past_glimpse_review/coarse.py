"""Does the raw earlier crop help predict the next coarse frame?"""
import importlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

C=importlib.import_module("artifacts.experiments.20261203_predictive_eye.collect")
A=importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
M,E,D,CH=C.M,C.E,C.D,C.C
DEV=torch.device("cuda")
OUT=Path(__file__).resolve().parent/"run"


@torch.no_grad()
def book(model,cfg,split):
    data=torch.load(C.OUT/f"{split}.pt",map_location="cpu",mmap=True,weights_only=True)
    eps,_,_,_,n=C.open_panel(cfg,split,96 if split=="train" else 48)
    assert [(e.shard,e.slot) for e in eps]==data["source"]
    h=torch.empty((len(data["ep"]),8,81,16),dtype=torch.float16)
    v=torch.empty((len(h),8))
    a=torch.empty(len(h),dtype=torch.long)
    for e,ep in enumerate(eps):
        idx=torch.nonzero(data["ep"]==e).flatten()
        if not len(idx): continue
        f=D.RP.episode_fields(ep.shard,ep.slot)
        frames=f["observations"][:n]
        with E.TR.autocast(DEV,cfg):
            pc=[CH.coarse(model.perception,x.to(DEV)) for x in frames.split(64)]
        p=torch.cat([z[0].half().cpu() for z in pc])
        l=torch.cat([z[1].float().cpu() for z in pc])
        ts=data["ts"][idx]
        h[idx]=p[ts[:,None]+torch.arange(-7,1)]
        v[idx]=l[ts]
        a[idx]=f["actions_taken"][ts].long()
    d={k:data[k].to(DEV) for k in ("p","belief","glimpses","cells","ep","kind")}
    # The book's 'p' is the next coarse observation, a target only.
    d["history"]=h.to(DEV)
    d["light_at_source"]=v.to(DEV)
    d["action"]=a.to(DEV)
    if split=="dev":
        for k in ("occupied","night","still"):
            d[k]=data[k]
    return d


class Reader(nn.Module):
    def __init__(self, direct):
        super().__init__()
        self.global_coarse=nn.Sequential(nn.Linear(81*16,24),nn.GELU())
        self.pose=nn.Embedding(81,16)
        self.ctx=nn.Sequential(nn.Linear(24*8+256+8+17,96),nn.GELU())
        self.out=nn.Sequential(nn.Linear(8*16+96+16+64,160),nn.GELU(),nn.Linear(160,16))
        self.direct=direct
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,d,idx):
        prior=d["history"][idx].float()
        p=d["cells"][idx]
        g=d["glimpses"][idx].float()
        if not self.direct:
            g=torch.zeros_like(g)
        i=p[:,None,:,None].expand(-1,8,-1,16)
        local=prior.gather(2,i).transpose(1,2).flatten(2)
        context=self.ctx(torch.cat([self.global_coarse(prior.flatten(-2)).flatten(1),d["belief"][idx,1].float(),
                              d["light_at_source"][idx],F.one_hot(d["action"][idx],17).float()],-1))
        x=torch.cat((local,context[:,None].expand(-1,9,-1),self.pose(p)),-1)
        return self.out(torch.cat((x[:,None].expand(-1,2,-1,-1),g),-1))+local[:,None,:,-16:]


def target(d,idx):
    return d["p"][idx].float().gather(1,d["cells"][idx,:,None].expand(-1,-1,16))


@torch.no_grad()
def score(m,d):
    rows=[]
    for i in torch.arange(len(d["ep"]),device=DEV).split(128):
        rows.append((m(d,i)-target(d,i)[:,None]).square().mean(-1).cpu())
    return torch.cat(rows).numpy()


def train(train,val,dev,direct,seed):
    torch.manual_seed(seed)
    m=Reader(direct).to(DEV)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.03)
    rng=torch.Generator(device=DEV).manual_seed(120412)
    best, weights = float("inf"), None
    log={}
    for u in range(801):
        if u:
            i=torch.randint(len(train["ep"]),(128,),device=DEV,generator=rng)
            opt.zero_grad(set_to_none=True)
            y=m(train,i)
            loss=(y-target(train,i)[:,None]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.param_groups[0]["lr"]=3e-4*(.1+.9*(1+math.cos(math.pi*u/800))/2)
            opt.step()
        if u in (0,100,300,600,800):
            value=float(score(m,val).mean())
            log[u]=value
            if value<best:
                best=value
                weights={k:v.detach().clone() for k,v in m.state_dict().items()}
            print("read",direct,seed,u,value,flush=True)
    m.load_state_dict(weights)
    return score(m,dev),log


def report(d,z):
    ep=d["ep"].cpu().numpy()
    panel=A.Panel(ep)
    cell=d["cells"].cpu().numpy()
    occ=np.take_along_axis(d["occupied"].numpy(),cell,1)
    kind=d["kind"].cpu().numpy()
    night=d["night"].numpy()
    group=dict(uniform=(kind==0,np.ones_like(cell,bool)),night_mob=((kind==2)&night,occ))
    o={}
    for k,(site,mask) in group.items():
        v=(z*mask[:,None]).sum(-1)/np.maximum(mask.sum(1)[:,None],1)
        o[k]=panel.paired(*v.T,site&mask.any(1))
    return o


if __name__=="__main__":
    torch.set_num_threads(2)
    model,cfg,_=E.load("start")
    d=[]
    for arm in ("train","val","dev"):
        d.append(book(model,cfg,arm))
        print("collected",arm,"rows",len(d[-1]["ep"]),flush=True)
    del model
    out={}
    for key,direct,seeds in (("coarse_only",False,(120413,)),("with_crop",True,(120413,120414))):
        out[key]=[]
        for seed in seeds:
            s,curve=train(*d,direct,seed)
            result=report(d[-1],s)
            out[key].append(dict(curve=curve,dev=result))
            print(key,seed,json.dumps(result),flush=True)
    (OUT/"direct_coarse.json").write_text(json.dumps(out,indent=2)+"\n")
