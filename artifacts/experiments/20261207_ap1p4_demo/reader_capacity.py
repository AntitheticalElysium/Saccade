"""Factor feature width, labeled native scenes and spatial context in the Pac-Man probe."""
import json
import argparse

import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D

from .hidden_evidence import collect, counts, detect, fallback_limit, raw, roots, train
from .play import load_reader
from .sampling_stability import AUDIT, FULL_READER, OUT, STOP


class PlayerHead(nn.Module):
    def __init__(self, z, width, contextual):
        super().__init__()
        self.register_buffer("mean", z.mean((0,1)))
        self.register_buffer("std", z.std((0,1)).clamp_min(1e-4))
        self.inp = nn.Linear(z.shape[-1], width)
        self.context = nn.Conv2d(width,width,3,padding=1,groups=width) if contextual else None
        self.body = nn.Linear(width, width)
        self.position, self.absent = nn.Linear(width,3), nn.Linear(width,1)

    def forward(self,z):
        h=F.gelu(self.inp(((z-self.mean)/self.std).clamp(-8,8)))
        if self.context is not None:
            h=h+self.context(h.transpose(1,2).reshape(len(h),-1,9,9)).flatten(2).transpose(1,2)
        h=F.gelu(self.body(h))
        p=self.position(h)
        logits=torch.cat((p[...,0],self.absent(h.amax(1))),dim=-1)
        return logits[:,None],p[:,None,...,1:].sigmoid()


def fit(z, xy, width, contextual, seed):
    torch.manual_seed(seed)
    model = PlayerHead(z,width,contextual)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    v=xy[:,0]; seen=v[...,0].isfinite()
    cell=(v.nan_to_num()/32).floor().long().clamp(0,8)
    index=cell[...,1]*9+cell[...,0]
    label=index.masked_fill(~seen,81)
    shift=(v.nan_to_num()/32-cell).clamp(0,1)
    for _ in range(400):
        i=torch.randint(len(z),(32,))
        logits, offset=model(z[i]); logits,offset=logits[:,0],offset[:,0]
        off=offset[torch.arange(len(i)),index[i]]
        loss=F.cross_entropy(logits,label[i])+(F.smooth_l1_loss(off,shift[i],reduction="none").sum(-1)*seen[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-refit",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    reader=load_reader(FULL_READER)
    old,cal,dev=[torch.load(OUT/f"hidden-{k}.pt", weights_only=True) for k in ("train","cal","dev")]
    path=OUT/"hidden-capacity-train.pt"
    if path.exists():
        more=torch.load(path,weights_only=True)
    else:
        model,cfg=AUDIT.V4.load(STOP,torch.device("cpu"))
        episodes=D.load_split(cfg)["train"]
        excluded=set(old[3])|set(cal[3])
        jobs=[v for g in roots(episodes,excluded,64).values() for v in g]
        more=collect(model,cfg,episodes,jobs)
        torch.save(more,path)
    large=[torch.cat((old[i],more[i])) for i in range(3)]
    if args.joint_refit:
        baseline=raw(reader,dev[1])
        cal_raw=raw(reader,cal[1])
        result={"base":counts(baseline,dev[2])}
        pretrained = torch.load(OUT/"hidden-reader.pt",map_location="cpu",weights_only=True)
        for k,tape in (("original",old),("larger",large)):
            net=train(tape[0],tape[2])
            if k=="original":
                net.load_state_dict(pretrained["actor"])
                cut=pretrained["cut"]
            else:
                _,conf=detect(net,cal[0])
                cut=fallback_limit(cal_raw,conf,cal[2])
            pp,conf=detect(net,dev[0])
            fit=torch.where((baseline[...,0].isnan()&(conf>=cut))[...,None],pp,baseline)
            result[k]=counts(fit,dev[2])
            if k=="larger":
                torch.save(dict(actor=net.state_dict(),cut=cut,reader=reader.bundle_sha256,fit=len(tape[0]),
                                calibration=len(cal[0])), OUT/"hidden-reader-480.pt")
        (OUT/"hidden-joint-capacity.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)
        return
    a,b=raw(reader,cal[1])[:,:1],raw(reader,dev[1])[:,:1]
    arms=[("periphery480",large,1,64,False),("small160",old,0,64,False),("wide160",old,0,192,False),
          ("spatial160",old,0,64,True),("small480",large,0,64,False),("spatial480",large,0,64,True)]
    report={"baseline":counts(b,dev[2][:,:1]),"extra_scenes":len(more[0])}
    for name,data,idx,width,context in arms:
        results=[]
        for seed in (3367,3368,3370):
            net=fit(data[idx],data[2],width,context,seed)
            _,p=detect(net,cal[idx]); lim=fallback_limit(a,p,cal[2][:,:1])
            pred,q=detect(net,dev[idx]); recovered=torch.where((b[...,0].isnan() & (q>=lim))[...,None],pred,b)
            results.append(counts(recovered,dev[2][:,:1]))
        report[name]=dict(examples=len(data[0]),parameters=sum(a.numel() for a in net.parameters()),dev=results)
        print(name,report[name],flush=True)
    (OUT/"reader-capacity.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
