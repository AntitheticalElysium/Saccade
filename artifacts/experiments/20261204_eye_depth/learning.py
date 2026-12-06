"""Distinguish undertrained heads from a remaining frozen-representation gap."""
import importlib
import json
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")


def train(name,q,temp,teacher_scores=None,suffix="long"):
    train,val,dev = [torch.from_numpy(np.load(D.OUT/f"{name}_{split}.npy")).float()
                     for split in ("train","val","dev")]
    mu,std = train.mean((0,1)),train.std((0,1)).clamp_min(.02)
    for a in (train,val,dev):
        a.sub_(mu).div_(std)
    center = lambda x:x-x.mean(1,keepdim=True)
    target = {s:center(p) for s,p in q.items()}
    teacher = D.F.policy(q["dev"] if teacher_scores is None else teacher_scores,"joint",temp).numpy()
    torch.manual_seed(120687)
    head = D.F.Readout(train.shape[-1])
    opt = torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=.04)
    best=float("inf")
    val_history={}
    for step in range(1,3401):
        idx=torch.randint(len(train),(32,))
        opt.zero_grad(set_to_none=True)
        (center(head(train[idx]))-target["train"][idx]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in (100,200,400,650,850,1200,1700,2400,3400):
            with torch.no_grad():
                val_loss=float((center(head(val))-target["val"]).square().mean())
            val_history[step]=val_loss
            if val_loss<best:
                best,at=val_loss,step
                selected={k:v.detach().clone() for k,v in head.state_dict().items()}

    head.load_state_dict(selected)
    with torch.no_grad():
        pred=D.F.policy(head(dev),"joint",temp).numpy()
    a,b=[np.pad(np.cumsum(x,1),((0,0),(1,0))) for x in (teacher,pred)]
    same=np.maximum(np.minimum(a[:,1:],b[:,1:])-np.maximum(a[:,:-1],b[:,:-1]),0).sum(1)
    rec=dict(selected=at,validation_mse=best,validation_curve=val_history,
             same_draw=float(same.mean()),same_mode=float((pred.argmax(1)==teacher.argmax(1)).mean()),
             tv=float(abs(pred-teacher).sum(1).mean()/2))
    torch.save(dict(model=selected,mean=mu,std=std,temp=temp),D.OUT/f"head_{name}_{suffix}.pt")
    np.save(D.OUT/f"policy_{name}_{suffix}.npy",pred)
    return rec


def main(direct=False):
    torch.set_num_threads(2)
    ck=torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    teacher=D.F.Readout(len(ck["mean"])).eval().requires_grad_(False)
    teacher.load_state_dict(ck["head"])
    temp=ck["select"]["joint"]["temp"]
    q={s:D.F.predictions(np.load(D.B.OUT/f"{s}.npz")["features"],teacher,ck["mean"],ck["std"])
       for s in ("train","val","dev")}
    result={}
    names = ("d3","d4_empty") if direct else ("d1","d3","d4_empty")
    if direct:
        world_scores={s:torch.from_numpy(np.load(D.B.OUT/f"{s}.npz")["value"])/ck["scale"] for s in q}
    for name in names:
        if direct:
            result[name]=train(name,world_scores,temp,q["dev"],"direct")
        else:
            result[name]=train(name,q,temp)
        path="direct_learning.json" if direct else "learning.json"
        (D.OUT/path).write_text(json.dumps(result,indent=2)+"\n")
        print(name,result[name],flush=True)


if __name__=="__main__":
    main("--direct" in ARGS)
