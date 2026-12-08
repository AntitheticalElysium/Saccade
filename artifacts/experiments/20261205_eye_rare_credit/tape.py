"""Label coverage, then matched fits with dense or sparse credit per channel."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

S=importlib.import_module("artifacts.experiments.20261205_ap1_eye_schedule.supervision")
D=S.D
OUT=Path(__file__).resolve().parent/"run"


def eda(raw):
    z=raw["value"]
    r=raw["rows"]
    rng=np.random.default_rng(121501)
    groups=(("regular",r[:,2]>0),("negative",r[:,3]>0))
    result={}
    for name,m in groups:
        reward=z[m,:,0]
        centred=reward-reward.mean(1,keepdims=True)
        spans=np.ptp(reward,axis=1)
        gains=centred.max(1)
        dense=gains.mean()
        masks=rng.random((4096,len(reward),49),dtype=np.float32).argpartition(4,axis=-1)[...,:4]
        sparse=np.take_along_axis(centred[None],masks,axis=2).max(-1)
        result[name]=dict(n=len(reward),range_q=np.quantile(spans,[.1,.5,.9,.99]).tolist(),
                          oracle_gain=float(dense),top_four_gain=float(sparse.mean()),
                          high_information_share=float((spans>.1).mean()),
                          sampled_at_least_half=float((sparse>=.5*gains[None]).mean()),
                          top_10percent_gain_share=float(np.sort(gains)[-max(1,len(gains)//10):].sum()/gains.sum()))
    return result


def train(x,raw,scale,nr,nv,seed):
    torch.manual_seed(seed)
    model=D.F.Readout(x.shape[-1])
    mean=x.float().mean((0,1))
    std=x.float().std((0,1)).clamp_min(.02)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.05)
    gen=torch.Generator().manual_seed(seed+10)
    order=torch.rand(raw.shape[:2],generator=torch.Generator().manual_seed(seed+23)).argsort(-1)
    take=max(nr,nv)
    w=order[:,:take]
    x=x.gather(1,w[...,None].expand(-1,-1,x.shape[-1]))
    credit=raw.gather(1,w[...,None].expand(-1,-1,2))/scale
    centre=lambda z:z-z.mean(1,keepdim=True)
    for _ in range(700):
        i=torch.randint(len(x),(32,),generator=gen)
        y=model((x[i].float()-mean)/std)
        score=credit[i]
        parts=[(centre(y[:,:n,j])-centre(score[:,:n,j])).square().mean() for j,n in enumerate((nr,nv))]
        opt.zero_grad(set_to_none=True)
        (sum(parts)/2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
    return model,mean,std


def main():
    torch.set_num_threads(2)
    raw,x,scale=S.load()
    fixed=D.F.fixed(24)
    source=torch.from_numpy(x["train"])
    labels=torch.from_numpy(raw["train"]["value"])
    old=torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    head=D.F.Readout(len(old["mean"]))
    head.load_state_dict(old["head"])
    q=D.F.predictions(x["dev"],head,old["mean"],old["std"])
    ref=D.F.policy(q,"joint",.125).numpy()
    refs={"chooser":raw["dev"]["chooser"],"original":ref,"fixed":fixed}
    dev=raw["dev_full"]
    result={"EDA":{k:eda(raw[k]) for k in ("train","val","dev")}}
    (OUT/"tape.json").write_text(json.dumps(result,indent=2)+"\n")
    for nr,nv in ((4,4),(49,4),(49,49)):
        for seed in (120501,120502,120503,120504):
            m,mu,std=train(source,labels,scale,nr,nv,seed)
            val=D.F.predictions(x["val"],m,mu,std)
            p=D.F.predictions(x["dev"],m,mu,std)
            temp=D.F.select(raw["val"],val,scale)["joint"]["temp"]
            prob=D.F.policy(p,"joint",temp).numpy()
            s=D.F.summaries(prob,dev["value"][:,:,[0,2]],refs,dev["rows"])
            key=f"{nr}_{nv}_{seed}"
            result[key]=dict(temp=temp,scores=s)
            torch.save(dict(head=m.state_dict(),mean=mu,std=std,temp=temp,scale=scale),OUT/f"head_{key}.pt")
            print(key,s["natural"]["original"][1],s["negative"]["original"][0],flush=True)
            (OUT/"tape.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
