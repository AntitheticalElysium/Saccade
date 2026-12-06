"""Fit the head with consolidated old and new labels instead of repeatedly overwriting it."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from .live_steps import D, L, OUT, T


def prep(x,rew,win,vis,scale,mu,std):
    feat=(x.float()-mu)/std
    vis_feat=feat.gather(1,win[...,None].expand(-1,-1,feat.shape[-1]))
    return feat,vis_feat,(rew-rew.mean(1,keepdim=True))/scale[0],(vis-vis.mean(1,keepdim=True))/scale[1]


def fit(old,fresh,mixed,distill,seed):
    torch.manual_seed(seed)
    model=D.F.Readout(old[0].shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.05)
    gen=torch.Generator().manual_seed(seed+123)
    for _ in range(700):
        loss=0
        for batch in ((old,fresh) if mixed else (old,)):
            i=torch.randint(len(batch[0]),(16 if mixed else 32,),generator=gen)
            r=model(batch[0][i])[...,0]
            v=model(batch[1][i])[...,1]
            target=batch[2][i]
            err=((r-r.mean(1,keepdim=True)-target).square().mean()+(v-v.mean(1,keepdim=True)-batch[3][i]).square().mean())/2
            if distill:
                teacher=(target/.25).softmax(1)
                err=.75*err+.25*F.kl_div((r/.25).log_softmax(1),teacher,reduction="batchmean")
            loss=loss+err/(2 if mixed else 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    return model.eval()


def main():
    torch.set_num_threads(2)
    raw,x,scale=T.load()
    dense=torch.from_numpy(x["train"])
    m=dense.float().mean((0,1))
    s=dense.float().std((0,1)).clamp_min(.02)
    val=raw["val"]
    old=torch.load(L.OUT/"head_49_49_120501.pt",map_location="cpu",weights_only=True)
    net=D.F.Readout(len(m))
    net.load_state_dict(old["head"])
    def policy(net,mean=m,std=s):
        q=D.F.predictions(x["val"],net,mean,std)
        return .8*D.F.policy(q,"joint",.125).numpy()+.2/49
    baseline=policy(net,old["mean"],old["std"])
    fresh=torch.load(OUT/"new_tape.pt",map_location="cpu",weights_only=True)
    fresh=prep(fresh[0],fresh[1],fresh[2][:,:4],fresh[3][:,:4],scale,m,s)
    v=torch.from_numpy(raw["train"]["value"])
    result={}
    for seed in (122251,122252,122253):
        windows=torch.rand(v.shape[:2],generator=torch.Generator().manual_seed(seed+1)).argsort(-1)[:,:4]
        original=prep(dense,v[...,0],windows,v[...,1].gather(1,windows),scale,m,s)
        for name,mixed,distill in (("archive",False,False),("consolidated",True,False),("consolidated_kl",True,True)):
            model=fit(original,fresh,mixed,distill,seed)
            d=((policy(model)-baseline)[...,None]*val["value"]).sum(1)
            key=f"{name}_{seed}"
            result[key]=[float(d[val["rows"][:,2]>0,1].mean()),float(d[val["rows"][:,3]>0,0].mean())]
            torch.save(dict(head=model.state_dict(),mean=m,std=s,scale=scale),OUT/f"live_{key}.pt")
            print(key,result[key],flush=True)
            (OUT/"refit_val.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
