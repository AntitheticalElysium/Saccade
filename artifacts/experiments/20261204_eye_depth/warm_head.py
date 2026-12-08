"""Adapt the existing full gaze head to its current-only eight-block input."""
import importlib
import json

import numpy as np
import torch

D=importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")


def main():
    torch.set_num_threads(2)
    ck=torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    n=len(ck["mean"])
    head=D.F.Readout(n)
    head.load_state_dict(ck["head"])
    temp=ck["select"]["joint"]["temp"]
    splits=("train","val","dev")
    raw={s:dict(np.load(D.B.OUT/f"{s}.npz")) for s in splits}
    target={s:D.F.predictions(z["features"],head.eval(),ck["mean"],ck["std"]) for s,z in raw.items()}
    x={s:(torch.from_numpy(np.load(D.OUT/f"d8_empty_{s}.npy")[:,:,:n].copy()).float()-ck["mean"])/ck["std"]
       for s in splits}
    ctr=lambda q:q-q.mean(1,keepdim=True)
    y={s:ctr(p) for s,p in target.items()}
    with torch.no_grad():
        best=float((ctr(head(x["val"]))-y["val"]).square().mean())
    initial=best
    best_at=0
    selected={k:v.detach().clone() for k,v in head.state_dict().items()}
    opt=torch.optim.AdamW(head.parameters(),lr=3e-5,weight_decay=.04)
    rng=torch.Generator().manual_seed(120687)
    vals={0:best}
    for step in range(1,851):
        idx=torch.randint(len(x["train"]),(32,),generator=rng)
        opt.zero_grad(set_to_none=True)
        (ctr(head(x["train"][idx]))-y["train"][idx]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in (25,50,100,200,400,650,850):
            with torch.no_grad():
                val=float((ctr(head(x["val"]))-y["val"]).square().mean())
                vals[step]=val
            if val<best:
                best,best_at=val,step
                selected={k:t.detach().clone() for k,t in head.state_dict().items()}
    head.load_state_dict(selected)
    with torch.no_grad():
        score=head(x["dev"])
    a,b=(D.F.policy(s,"joint",temp).numpy() for s in (target["dev"],score))
    ca,cb=[np.pad(np.cumsum(z,1),((0,0),(1,0))) for z in (a,b)]
    agree=np.maximum(np.minimum(ca[:,1:],cb[:,1:])-np.maximum(ca[:,:-1],cb[:,:-1]),0).sum(1)
    result=dict(initial_validation_mse=initial,best_validation_mse=best,best_update=best_at,
                validation_curve=vals,same_draw=float(agree.mean()),
                same_mode=float((a.argmax(1)==b.argmax(1)).mean()),tv=float(abs(a-b).sum(1).mean()/2))
    (D.OUT/"warm_head.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
