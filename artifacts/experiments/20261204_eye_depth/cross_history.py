"""Can a shallow query read a shared cached field from the last real observation?"""
import importlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")


class HistoryReadout(nn.Module):
    def __init__(self,current,past):
        super().__init__()
        self.present = nn.Linear(current,96)
        self.store = nn.Linear(past,192)
        self.query = nn.Linear(96,96,bias=False)
        self.output = nn.Linear(96,2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.current = current

    def prepare(self, past):
        k,v = self.store(past).chunk(2,-1)
        return tuple(z.unflatten(-1,(4,24)).transpose(1,2) for z in (k,v))

    def read(self, current, cache):
        hidden = F.gelu(self.present(current))
        q = self.query(hidden).unflatten(-1,(4,24)).transpose(1,2)
        k,v = cache
        context = F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2)
        return self.output(F.gelu(hidden+context))

    def forward(self, field):
        now,prior=field.split((self.current,field.shape[-1]-self.current),dim=-1)
        return self.read(now,self.prepare(prior))


def main():
    torch.set_num_threads(1)
    ck = torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    teacher = D.F.Readout(len(ck["mean"])).eval().requires_grad_(False)
    teacher.load_state_dict(ck["head"])
    temp = ck["select"]["joint"]["temp"]
    splits = ("train","val","dev")
    old = {s:dict(np.load(D.B.OUT/f"{s}.npz")) for s in splits}
    q = {s:D.F.predictions(z["features"],teacher,ck["mean"],ck["std"]) for s,z in old.items()}
    data = {s:torch.from_numpy(np.load(D.OUT/f"d2_prev_{s}.npy")).float() for s in splits}
    mu,std = data["train"].mean((0,1)),data["train"].std((0,1)).clamp_min(.02)
    for s in splits:
        data[s].sub_(mu).div_(std)
    w = data["train"].shape[-1]//7
    center = lambda y:y-y.mean(1,keepdim=True)
    target = {s:center(y) for s,y in q.items()}
    torch.manual_seed(120687)
    head = HistoryReadout(3*w,4*w)
    opt = torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=.04)
    best=float("inf")
    for step in range(1,851):
        i=torch.randint(len(data["train"]),(32,))
        opt.zero_grad(set_to_none=True)
        (center(head(data["train"][i]))-target["train"][i]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in (100,200,400,650,850):
            with torch.no_grad():
                score=float((center(head(data["val"]))-target["val"]).square().mean())
            if score<best:
                best=score
                selected={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(selected)
    result={"validation_mse":best}
    with torch.no_grad():
        raw=data["dev"]
        ep=old["dev"]["rows"][:,0]
        wrong=(np.arange(len(ep))+len(ep)//2)%len(ep)
        assert (ep[wrong]!=ep).all()
        swapped=torch.cat((raw[:,:,:3*w],raw[wrong,:,3*w:]),-1)
        teacher_p=D.F.policy(q["dev"],"joint",temp).numpy()
        for name,z in (("actual",raw),("other_episode",swapped)):
            pred=head(z)
            p=D.F.policy(pred,"joint",temp).numpy()
            acol,bcol=[np.pad(np.cumsum(a,1),((0,0),(1,0))) for a in (teacher_p,p)]
            result[name]=dict(mse=float((center(pred)-target["dev"]).square().mean()),
                              tv=float(abs(p-teacher_p).sum(1).mean()/2),
                              same_mode=float((p.argmax(1)==teacher_p.argmax(1)).mean()),
                              same_draw=float(np.maximum(np.minimum(acol[:,1:],bcol[:,1:])
                                             -np.maximum(acol[:,:-1],bcol[:,:-1]),0).sum(1).mean()))
    torch.save(dict(model=selected,mean=mu,std=std,temp=temp),D.OUT/"head_d2_cross.pt")
    (D.OUT/"cross_history.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
