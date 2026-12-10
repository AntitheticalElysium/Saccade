"""Read factual score digits from frozen observed sharp and coarse tokens."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from saccade import data as D, model as M
from artifacts.pacman_display.world import load_world

from .hud import E, HUD, OUT, fixed


def rows(cfg,split,cap,seed):
    rng=np.random.default_rng(seed)
    eps=D.load_split(cfg)[split]
    if split=="dev" and E.SEALED.exists():
        deny={q["key"] for q in json.loads(E.SEALED.read_text())["trials"]}
        eps=[e for e in eps if e.key not in deny]
    eligible=[i for i,e in enumerate(eps) if e.T>96]
    for i in rng.permutation(eligible)[:cap]:
        ep=eps[i]
        f=D.episode_fields(ep)
        points=np.r_[0,f["rewards"].numpy().cumsum()].astype(np.int64)
        times=np.flatnonzero((points>0)&(np.arange(len(points))>=64))
        if len(times):
            choice=rng.choice(times,min(16,len(times)),replace=False)
            frames=np.stack([D.frames_of(ep,int(t),int(t))[0] for t in choice])
            yield ep.key,frames,points[choice]


@torch.inference_mode()
def collect(model,cfg,split,count,seed):
    out=[]
    for key,frames,labels in rows(cfg,split,count,seed):
        x=torch.from_numpy(frames)
        look=fixed(len(x),HUD)
        ids=M.window(look)
        p,_=model.perception.periphery(x)
        coarse=p[torch.arange(len(x))[:,None],ids].flatten(1)
        sharp=model.perception.sharp(M.crop(x,look)).flatten(1)
        out.append((key,coarse,sharp,labels))
    return {"keys":[k for k,_,_,_ in out],"coarse":torch.cat([row[1] for row in out]),
            "sharp":torch.cat([row[2] for row in out]),"score":torch.as_tensor(np.concatenate([row[3] for row in out]))}


def read(train,dev,slot):
    x=train[slot]; w=dev[slot]
    m=x.mean(0); s=x.std(0).clamp_min(.02)
    x=(x-m)/s; w=(w-m)/s
    head=nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU(),nn.Linear(96,70))
    rng=torch.Generator().manual_seed(120692)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    powers=10**torch.arange(6,-1,-1)
    target=(train["score"][:,None]//powers)%10
    for _ in range(700):
        take=torch.randint(len(x),(128,),generator=rng)
        pred=head(x[take]).reshape(-1,10)
        loss=F.cross_entropy(pred,target[take].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pred=head(w).reshape(-1,7,10).argmax(-1)
        digits=(dev["score"][:,None]//powers)%10
        exact=(pred*powers).sum(1)==dev["score"]
        novel=~torch.isin(dev["score"],train["score"].unique())
        return dict(digit_accuracy=float((pred==digits).float().mean()),exact=int(exact.sum()),
                    exact_fraction=float(exact.float().mean()),novel_value_cases=int(novel.sum()),
                    exact_novel_values=int(exact[novel].sum()),
                    digit_accuracy_by_place=(pred==digits).float().mean(0).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,required=True)
    a=ap.parse_args()
    torch.manual_seed(120691)
    torch.set_num_threads(2)
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    train=collect(model,cfg,"train",120,120693)
    dev=collect(model,cfg,"dev",64,120694)
    assert set(train["keys"]).isdisjoint(dev["keys"])
    report={"train_frames":len(train["score"]),"dev_frames":len(dev["score"]),"dev_episodes":len(dev["keys"])}
    for k in ("coarse","sharp"):
        report[k]=read(train,dev,k)
    (OUT/"v3_08_digits.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
