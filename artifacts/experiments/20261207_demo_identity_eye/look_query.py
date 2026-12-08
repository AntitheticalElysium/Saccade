"""A frozen-feature check of adding a one-way look query to joint-outcome credit."""
import importlib
import json

import torch
from torch import nn

from .gaze_policy import OUTCOME, RUN

REFERENCE=importlib.import_module("artifacts.experiments.20261207_eye_outcome_credit.fit")


class Readout(nn.Module):
    def __init__(self,width,query):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(width,48),nn.GELU())
        self.head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        self.query=nn.Parameter(torch.randn(48)*.02) if query else None

    def forward(self,x):
        p=self.stem(x)
        if self.query is None:
            context=p.mean(1)
        else:
            weights=(p@self.query).softmax(1)
            context=(weights[...,None]*p).sum(1)
        return self.head(torch.cat((p,context[:,None].expand_as(p)),-1))[...,0]


def center(x):
    return x-x.mean(1,keepdim=True)


def fit(x,y,query,seed):
    torch.manual_seed(seed)
    net=Readout(x.shape[-1],query)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for _ in range(420):
        ix=torch.randint(len(x),(24,))
        pred=center(net(x[ix]))
        loss=nn.functional.smooth_l1_loss(pred,y[ix],beta=.25)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return net.eval()


def main():
    torch.set_num_threads(2)
    result={}
    for domain in ("pacman","craftax"):
        def load(k):
            return torch.load(OUTCOME/domain/(k+".pt"),weights_only=True,map_location="cpu")
        saved=load("reference")
        tapes=[load(k) for k in ("train","monitor","dev")]
        assert all(t["digest"]==saved["digest"] for t in tapes)
        x=[((t["x"].float()-saved["mean"])/saved["std"]).clamp(-8,8) for t in tapes]
        base=REFERENCE.reference(saved)
        with torch.no_grad():
            logits=[base(v).sum(-1) for v in x]
        residual=center(tapes[0]["y"].sum(-1)/saved["scale"][0]-base(x[0])[...,0])
        result[domain]={}
        for k,query in (("mean_context",False),("look_query",True)):
            numbers=[]
            for seed in (5103,5104,5105):
                net=fit(x[0],residual,query,seed)
                with torch.no_grad():
                    cal={**tapes[1],"base":logits[1]}
                    choice,_=REFERENCE.select(cal,net(x[1]),saved["temperature"])
                    estimated=logits[-1]+choice["alpha"]*net(x[-1])
                    reading=REFERENCE.inspect(tapes[-1],estimated,logits[-1],saved["temperature"],.4)
                numbers.append(dict(alpha=choice["alpha"],params=sum(p.numel() for p in net.parameters()),
                                    measures=reading["versus_incumbent"]))
            result[domain][k]=numbers
            print(domain,k,[(r["alpha"],r["measures"]["terminal"]["continuation"]["mean"],
                             r["measures"]["changed_reward"]["reward"]["mean"]) for r in numbers],flush=True)
    (RUN/"look-query.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
