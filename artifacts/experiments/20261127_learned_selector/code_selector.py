"""Learn to fetch from relative location codes, without the overlap-score inputs."""
from collections import defaultdict
import json
import os

import numpy as np
import torch
from torch import nn

import probe as P

OUT=P.OUT


class CodeSelector(nn.Module):
    def __init__(self, motion_dims):
        super().__init__()
        self.motion_dims=motion_dims
        self.net=nn.Sequential(nn.Linear(P.FR.NF-5+2*motion_dims,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,1))

    def forward(self, inputs):
        return self.net(inputs.float())[...,0]


def features(mem, b,t,xq,facts):
    # The transition's own learned decoder expresses relative displacements.
    # Compact units are for conditioning the MLP, never a selection threshold.
    f = facts[...,5:].float()
    relative=mem.dec(xq)[:,None]-mem.dec(mem.TH[b,:facts.shape[1]])
    incoming=(mem.dec(xq)-mem.dec(mem.TH[b,(t-1).clamp_min(0)]))[:,None].expand_as(relative)
    return torch.cat((f,relative/8,incoming),-1)


def records(parts, episodes, max_frames=624):
    for ix in range(0,len(episodes),8):
        group=[]
        for row in episodes[ix:ix+8]:
            n=min(len(row["p"]), max_frames)
            group.append({k:torch.as_tensor(row[k])[:n] for k in ("p","v","g","fix","prev_action","pos")})
        saved=[]
        def hook(mem, tt, x, active):
            t=mem.frame
            if t < 9 or t % 3:
                return
            b=torch.nonzero(active,as_tuple=True)[0]
            if not len(b):
                return
            cover,ok=P.SD.cover_of(mem,b,tt[b],x[b],t)
            kind,age=P.SD.kinds_of(cover,tt[b])
            needed=kind==1
            use=torch.nonzero(needed.any(-1),as_tuple=True)[0]
            if not len(use):
                return
            f,_=mem.facts(b,tt[b],x[b],t)
            p=features(mem,b,tt[b],x[b],f)
            for i in use.tolist():
                v=ok[i]
                saved.append((p[i,v].half().cpu(),f[i,v,0].half().cpu(),cover[i,v][:,needed[i]].cpu(),age[i,needed[i]].cpu()))
        P.FR.run_lanes(parts,group,hook=hook)
        yield from saved
        print("encoded episodes",ix+len(group),flush=True)


@torch.no_grad()
def measure(rows,rank):
    totals=defaultdict(lambda:np.zeros((3,2),dtype=np.int64))
    for x,prior,cov,age in rows:
        for name,s in (("geometry_prior",prior),("learned_codes",rank(x.to(P.DEV)).cpu())):
            ix=len(s)-1-s.flip(0).argsort(descending=True,stable=True)[:4]
            hit=cov[ix].any(0)
            for j,(lo,hi) in enumerate(((2,16),(17,64),(65,10**6))):
                b=(age>=lo)&(age<=hi)
                totals[name][j]+=int((hit&b).sum()),int(b.sum())
    return {k:{"counts":v.tolist(),"coverage":(v[:,0]/v[:,1]).tolist(),"overall":float(v[:,0].sum()/v[:,1].sum())} for k,v in totals.items()}


def main():
    torch.manual_seed(3639)
    parts=P.PL.load()
    train=P.LOC.train_data()
    test=torch.load(P.LOC.LM.DATA/"tokens_panel.pt",map_location="cpu",weights_only=False)
    tr=list(records(parts,train[:int(os.environ.get("CODE_SELECTOR_TRAIN","80"))]))
    te=list(records(parts,test[:int(os.environ.get("CODE_SELECTOR_TEST","72"))]))
    x,gain,_=P.sampled_training([(a,c,age) for a,_,c,age in tr])
    rank=CodeSelector((x.shape[1]-(P.FR.NF-5))//2).to(P.DEV)
    opt=torch.optim.AdamW(rank.parameters(),lr=0.002)
    # Unit-normalized overlap would largely fit zeros. Keep gradients from
    # high-coverage donors and teach ordering over valid alternatives directly.
    for ep in range(28):
        tot=0.
        for ix in torch.randperm(len(x),device=P.DEV).split(2048):
            yt=gain[ix]
            l=((rank(x[ix])-yt.log1p()).square()*torch.where(yt>0,3.,1.)).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
            tot+=float(l.detach())*len(ix)
        if ep in (0,7,15,27):
            print("epoch",ep,"loss",tot/len(x),flush=True)
    s=measure(te,rank.eval())
    torch.save({"motion_dims":rank.motion_dims,"weights":rank.state_dict()},OUT/"code_selector.pt")
    (OUT/"code_coverage.json").write_text(json.dumps(s,indent=2)+"\n")
    print(json.dumps(s,indent=2),flush=True)


if __name__=="__main__":
    main()
