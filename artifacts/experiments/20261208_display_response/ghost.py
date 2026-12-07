"""Test if local motion retains additional named actor evidence on noisy frames."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .samples import T,OUT
from .phase import WINDOW


class Heatmap(nn.Module):
    def __init__(self,steps):
        super().__init__()
        self.steps=steps
        self.register_buffer("std",torch.ones(16))
        self.local=nn.Sequential(nn.Linear(16*steps,80),nn.GELU(),nn.Linear(80,64),nn.GELU())
        self.surround=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GELU())
        self.fields=nn.Linear(64,12)
        self.none=nn.Linear(64,4)

    def forward(self,p):
        inputs=p[:,-self.steps:].transpose(1,2).float()/self.std
        x=self.local(inputs.flatten(2))
        context=self.surround(x.transpose(1,2).reshape(-1,64,9,9)).flatten(2).transpose(1,2)
        x=x+context
        f=self.fields(x).reshape(-1,81,4,3).transpose(1,2)
        return torch.cat([f[...,0],self.none(x.amax(1))[:,:,None]],2),f[...,1:].sigmoid()


def load(split):
    folder=T.READER.parent
    a=np.load(folder/("tokens_dev.npz" if split=="dev" else "tokens_train.npz"))
    y=np.load(folder/f"ghost_labels_{split}.npz")
    off=a["offsets"]
    t=np.concatenate([np.arange(off[i],off[i+1]) for i in y["episodes"]])
    first=np.concatenate([np.repeat(off[i],off[i+1]-off[i]) for i in y["episodes"]])
    assert len(t)==len(y["named"])
    idx=np.maximum(t[:,None]+np.arange(-2,1),first[:,None])
    return torch.from_numpy(a["P"]).cuda(),torch.tensor(idx,device="cuda"),torch.from_numpy(y["named"]).float().cuda()


def fit(steps,train,noise):
    p,indices,y=train
    torch.manual_seed(317)
    model=Heatmap(steps).cuda()
    model.std.copy_(p[::8].float().flatten(0,1).std(0).clamp_min(.0001))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    xy=y.nan_to_num()/32
    cell=xy.floor().long().clamp(0,8)
    present=torch.isfinite(y[...,0])
    target=(cell[...,1]*9+cell[...,0]).masked_fill(~present,81)
    for i in range(2800):
        if i in (2000,2550):
            opt.param_groups[0]["lr"]*=.3
        idx=torch.randint(len(y),(128,),device="cuda")
        x=p[indices[idx]].float()
        if noise:
            x+=torch.randn_like(x)*model.std*torch.rand((128,1,1,1),device="cuda")*.12
            x[:12,-1]*=.12
        z,o=model(x)
        expected=target[idx]
        predicted=o.gather(-2,expected.clamp_max(80)[...,None,None].expand(-1,-1,1,2)).squeeze(-2)
        diff=(predicted-(xy[idx]-cell[idx])).square().sum(-1)
        loss=F.cross_entropy(z.flatten(0,1),expected.flatten())+10*(diff*present[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    return model.eval()


@torch.inference_mode()
def check(model,group):
    x,idx,y=group
    p=[];points=[]
    for i in idx.split(256):
        z,o=model(x[i])
        q,cell=z.softmax(-1)[...,:81].max(-1)
        point=torch.stack([cell%9,cell//9],-1)+o.gather(-2,cell[...,None,None].expand(-1,-1,1,2)).squeeze(-2)
        p.append(q);points.append(point*32)
    near=(torch.cat(points)-y).norm(dim=-1)<=8
    here=y[...,0].isfinite()
    report={}
    for cut in (.4,.6,.8,.9,.95,.99):
        shown=torch.cat(p)>cut
        report[str(cut)]=dict(visible=int(here.sum()),missed=int((here&~shown).sum()),
                              false=int((~here&shown).sum()),near=int((near&shown).sum()))
    return report


def main():
    torch.set_num_threads(2)
    train=load("fit");valid=load("cal");dev=load("dev")
    report={}
    for name,steps,noise in (("current",1,False),("temporal",3,False),("corrupt",3,True)):
        net=fit(steps,train,noise)
        report[name]=dict(cal=check(net,valid),dev=check(net,dev))
        torch.save(dict(steps=steps,params=net.state_dict()),OUT/f"{name}_ghost.pt")
        (OUT/"ghost_test.json").write_text(json.dumps(report,indent=2))
        print(name,report[name]["dev"],flush=True)


if __name__=="__main__":
    main()
