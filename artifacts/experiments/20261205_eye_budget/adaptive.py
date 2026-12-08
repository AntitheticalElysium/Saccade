"""Use sparse observed scores to allocate a fixed remaining look budget."""
import json

import numpy as np
import torch

from .budget import D, F, OUT, S, SEEDS, scenes


def choose(y,windows,kind,seed):
    n=len(y)
    used=torch.full((n,),10,dtype=torch.long)
    if kind=="uniform":
        return used
    rng=np.random.default_rng(seed)
    used.fill_(4)
    span=y.gather(1,windows[:,:4,None].expand(-1,-1,2))[...,0].float()
    ordering=rng.permutation(n)
    if kind=="spread":
        top=np.argsort((span.max(1).values-span.min(1).values).numpy())[::-1][:13]
        ordering=np.r_[top,ordering[~np.isin(ordering,top)]]
    used[ordering[:26]]=49
    used[ordering[26]]=10
    assert used.sum()==1960
    return used


def fit(x,y,windows,count,m,s,scale,seed):
    width=int(count.max())
    ids=windows[:,:width]
    x=(x.gather(1,ids[...,None].expand(-1,-1,x.shape[-1])).float()-m)/s
    y=y.gather(1,ids[...,None].expand(-1,-1,2))/scale
    keep=(torch.arange(width)[None,:]<count[:,None])[...,None]
    y=y-(y*keep).sum(1,keepdim=True)/count[:,None,None]
    torch.manual_seed(seed)
    h=F.Readout(x.shape[-1])
    opt=torch.optim.AdamW(h.parameters(),lr=2e-4,weight_decay=.05)
    g=torch.Generator().manual_seed(seed+10)
    for _ in range(700):
        i=torch.randint(len(x),(32,),generator=g)
        p=h(x[i])
        p=p-(p*keep[i]).sum(1,keepdim=True)/count[i,None,None]
        loss=(((p-y[i]).square()*keep[i]).sum(1)/count[i,None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(),1)
        opt.step()
    return h.eval()


def main():
    torch.set_num_threads(2)
    raw,x,scale=S.load()
    src=torch.from_numpy(x["train"])
    y=torch.from_numpy(raw["train"]["value"])
    m=src.float().mean((0,1))
    s=src.float().std((0,1)).clamp_min(.02)
    inc=torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    original=F.Readout(len(m))
    original.load_state_dict(inc["head"])
    policy=lambda q:.8*F.policy(q,"joint",.125).numpy()+.2/49
    baseline=policy(F.predictions(x["dev"],original,inc["mean"],inc["std"]))
    dev=raw["dev_full"]
    output={}
    for seed in SEEDS:
        ids=scenes(raw["train"],seed)(196)
        order=torch.rand(y.shape[:2],generator=torch.Generator().manual_seed(seed+23)).argsort(-1)[ids]
        values=y[ids]
        for name in ("uniform","random","spread"):
            count=choose(values,order,name,seed+23)
            h=fit(src[ids],values,order,count,m,s,scale,seed)
            q=policy(F.predictions(x["dev"],h,m,s))
            result=F.summaries(q,dev["value"][:,:,[0,2]],{"original":baseline},dev["rows"])
            rare=raw["train"]["rows"][ids,3]>0
            dense=count.numpy()==49
            extra=dict(rare_dense=int((rare&dense).sum()),n_dense=int(dense.sum()))
            key=f"{seed}/{name}"
            output[key]=dict(observed=result,**extra)
            print(key,result["natural"]["original"][1],result["negative"]["original"][0],extra,flush=True)
            (OUT/"adaptive.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
