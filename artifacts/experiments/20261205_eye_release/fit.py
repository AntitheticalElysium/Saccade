"""Conservative reward improvement using exact look counterfactuals."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

L=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.live")
T=importlib.import_module("artifacts.experiments.20261205_ap1_eye_schedule.supervision")
D,R,V=L.D,L.R,L.V
OUT=Path(__file__).resolve().parent/"run"


def feature(model,x):
    return model.net.net[:-1]((x.float()-model.mean)/model.std).detach()


def frozen_logits(model,x):
    return model.net.net[-1](x).sum(-1).detach()/.125


def train(head,train_x,logits,credits,visual,critical,strength,pixel_strength,retention):
    y=credits-credits.mean(1,keepdim=True)
    target=(logits+strength*y*critical[:,None]+pixel_strength*visual*~critical[:,None]).softmax(1)
    out=copy.deepcopy(head.net)
    opt=torch.optim.LBFGS([out.net[-1].weight],lr=1.,max_iter=44,line_search_fn="strong_wolfe",tolerance_grad=1e-8)
    w0=out.net[-1].weight.detach().clone()
    def closure():
        opt.zero_grad(set_to_none=True)
        w=out.net[-1].weight[0]-w0[0]
        updated=logits+(train_x@w)/.125
        loss=-(target*updated.log_softmax(1)).sum(1)
        loss=torch.where(critical,loss,retention*loss).mean()+.01*w.square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    torch.testing.assert_close(w0[1],out.net[-1].weight[1],rtol=0,atol=0)
    return out.eval()


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    # Archived features and optimizer fit are small enough for the CPU.
    L.DEV=V.DEV=torch.device("cpu")
    head=L.load_head(L.B.OUT/"head_120501.pt")
    raw,x,_=T.load()
    tr=torch.from_numpy(x["train"])
    val=torch.from_numpy(x["val"])
    critical=torch.from_numpy(raw["train"]["rows"][:,3]>0)
    labels=torch.from_numpy(raw["train"]["value"][...,0])
    visual=torch.from_numpy(raw["train"]["value"][...,1])
    visual=visual-visual.mean(1,keepdim=True)
    new=OUT/"dense_reward.pt"
    if new.exists():
        fx,fy,fr=torch.load(new,map_location="cpu",weights_only=True)
        tr=torch.cat((tr,fx),0)
        labels=torch.cat((labels,fy),0)
        critical=torch.cat((critical,fr),0)
        visual=torch.cat((visual,torch.zeros_like(fy)),0)
    print("fit scenes",len(tr),int(critical.sum()),flush=True)
    with torch.no_grad():
        hidden=feature(head,tr)
        truth=frozen_logits(head,hidden)
        val_hidden=feature(head,val)
        base=frozen_logits(head,val_hidden).softmax(1)
    q=raw["val"]["value"]
    natural=raw["val"]["rows"][:,2]>0
    event=raw["val"]["rows"][:,3]>0
    state={}
    checkpoints={}
    for strength in (1.,4.,16.):
        for pixel_strength,retain in ((0.,1.),(8.,1.),(24.,1.),(8.,4.),(24.,4.)):
            model=train(head,hidden,truth,labels,visual,critical,strength,pixel_strength,retain)
            with torch.no_grad():
                p=(model.net[-1](val_hidden).sum(-1)/.125).softmax(1)
                d=((p-base).numpy()[...,None]*q).sum(1)*.8
            tag=f"{strength}_{pixel_strength}_{retain}"
            state[tag]=[float(d[natural,1].mean()),float(d[event,0].mean())]
            checkpoints[tag]=model
    viable=[k for k,(v,r) in state.items() if v>=0 and r>0]
    best=max(viable or state,key=lambda k:state[k][1])
    out=checkpoints[best]
    torch.save(dict(head=out.state_dict(),mean=head.mean,std=head.std,scale=head.scale),OUT/"candidate.pt")
    result=dict(chosen=best,qualified_on_val=viable,metrics=state,scenes=len(tr),rare=int(critical.sum()))
    (OUT/"fit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
