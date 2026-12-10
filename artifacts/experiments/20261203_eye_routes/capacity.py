"""Show that a useful linear local feature can fit through 256 coordinates."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.danger")
R = D.R
OUT=Path(__file__).resolve().parent/"run"


def load(group, model):
    tape,z,target=D.load(group)
    module=model.belief.spatial_fusion
    with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
        lighting=z["lighting"][:,None,None].expand(-1,2,9,-1)
        p=z["periphery"][:,None].expand(-1,2,-1,-1)
        g=R.N.M.out_map(module.net(torch.cat((p,z["g"],lighting),-1)),module.clamp).float()
    row=tape["cells"]//9/4.-1
    col=tape["cells"]%9/4.-1
    base=torch.cat((z["periphery"],z["lighting"][:,None].expand(-1,9,-1),
                    torch.stack((row,col),-1),z["predicted"][:,1,None].expand(-1,9,-1)),-1)
    return tape,base,g,target


def main():
    torch.set_num_threads(2)
    model,_,_=R.N.E.load("start")
    (t,b,g,l),(d,v,f,y)=[load(group,model) for group in ("train","dev")]
    good=t["cells"]<63
    host=(l["hostile"][good]).float()
    weight=torch.where(host>0,.5/host.mean(),.5/(1-host.mean()))
    x=b[good]
    attr=g.transpose(1,2)[good]
    base=nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,1))
    prop=nn.Linear(f.shape[-1],1,bias=False)
    mu,s=x.mean(0),x.std(0).clamp_min(.015)
    sc=attr.std((0,1)).clamp_min(.015)
    gen=torch.Generator().manual_seed(120391)
    opt=torch.optim.AdamW(list(base.parameters())+list(prop.parameters()),lr=.002,weight_decay=.01)
    for _ in range(600):
        i=torch.randint(len(x),(512,),generator=gen)
        opt.zero_grad(set_to_none=True)
        h=base((x[i]-mu)/s)+prop(attr[i]/sc).squeeze(-1)
        err=F.binary_cross_entropy_with_logits(h,host[i,None].expand_as(h),reduction="none")
        (err*weight[i,None]).mean().backward()
        opt.step()
    with torch.no_grad():
        shared=base((v-mu)/s).squeeze(-1)
        raw=prop(f/sc).squeeze(-1)
        # This is precisely a linear map of each physical crop's scattered canvas:
        # one scalar per screen cell, 81 of the existing 256 coordinates.
        slots=d["cells"][:,None].expand(-1,2,-1)
        code=torch.zeros(len(v),2,256).scatter(2,slots,raw)
        equivalent=code.gather(2,slots)
        assert torch.equal(raw,equivalent)
        a=shared[:,None]+equivalent
        loss=F.binary_cross_entropy_with_logits(a,y["hostile"][:,None].expand_as(a).float(),reduction="none")
    ep=d["ep"][:,None].expand(-1,9).flatten().numpy()
    use=d["night"][:,None]&(d["cells"]<63)
    panel=R.P.Panel(ep)
    res={label:panel.paired(*loss.transpose(1,2).reshape(-1,2).numpy().T,(use&m).flatten().numpy())
          for label,m in (("occupied",y["hostile"]),("empty",~y["hostile"]))}
    res["allocated_coordinates"]=81
    res["unchanged_width"]=256
    (OUT/"capacity.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2),flush=True)


if __name__=="__main__":
    main()
