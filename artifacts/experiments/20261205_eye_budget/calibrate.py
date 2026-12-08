"""Select fixed reward and vision score multipliers using validation only."""
import copy
import json

import numpy as np
import torch

from .live_steps import D, L, OUT, T, V


def main():
    torch.set_num_threads(2)
    L.DEV=V.DEV=torch.device("cpu")
    raw,x,_=T.load()
    val=x["val"]
    y=raw["val"]["value"]
    rows=raw["val"]["rows"]
    ref=L.load_head(L.B.OUT/"head_120501.pt")
    score=D.F.predictions(val,ref.net,ref.mean,ref.std)
    original=D.F.policy(score,"joint",.125).numpy()
    result={}
    fits=(L.OUT/"head_49_49_120501.pt",OUT/"live_49_5e-05_0.5_4.pt")
    heads=[L.load_head(q) for q in fits]
    chosen=None
    for i,head in enumerate(heads):
        pred=D.F.predictions(val,head.net,head.mean,head.std)
        for rw in (.5,1.,2.):
            for vw in (.5,1.,2.):
                scores=pred*torch.tensor([rw,vw])
                p=D.F.policy(scores,"joint",.125).numpy()
                d=((p-original)[...,None]*y).sum(1)*.8
                values=[float(d[rows[:,2]>0,1].mean()),float(d[rows[:,3]>0,0].mean())]
                result[f"{i}_{rw}_{vw}"]=values
                if values[0]>0 and values[1]>0 and (chosen is None or values[1]>chosen[-1][1]):
                    chosen=i,rw,vw,values
    if chosen is not None:
        i,rw,vw,_=chosen
        h=heads[i]
        model=copy.deepcopy(h.net)
        with torch.no_grad():
            w=torch.tensor([rw,vw])
            model.net[-1].weight.mul_(w[:,None])
            if model.net[-1].bias is not None:
                model.net[-1].bias.mul_(w)
        torch.save(dict(head=model.state_dict(),mean=h.mean,std=h.std,scale=h.scale),OUT/"calibrated.pt")
    (OUT/"calibration.json").write_text(json.dumps(dict(sweep=result,selected=chosen),indent=2)+"\n")
    print(chosen,flush=True)


if __name__=="__main__":
    main()
