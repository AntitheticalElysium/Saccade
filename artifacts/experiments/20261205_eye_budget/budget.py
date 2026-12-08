"""Matched label budget with independently varied numbers of scenes and looks."""
import json
import sys
from pathlib import Path
from importlib import import_module

import numpy as np
import torch

ARGS=sys.argv[1:]
S=import_module("artifacts.experiments.20261205_ap1_eye_schedule.supervision")
F,D=S.F,S.D
OUT=Path(__file__).resolve().parent/"run"
SEEDS=tuple(range(122001,122005))


def scenes(raw,seed):
    rng=np.random.default_rng(seed)
    flags=raw["rows"][:,3]>0
    strata=[rng.permutation(np.flatnonzero(flags==j)) for j in (False,True)]

    def select(n):
        rare=int(round(n*flags.mean()))
        return np.r_[strata[0][:n-rare],strata[1][:rare]]
    return select


def fit(x,labels,looks,scale,mu,std,seed,objective="regression",same_scenes=False):
    selected=(x.gather(1,looks[...,None].expand(-1,-1,x.shape[-1])).float()-mu)/std
    labels=labels.gather(1,looks[...,None].expand(-1,-1,2))/scale
    labels=labels-labels.mean(1,keepdim=True)
    torch.manual_seed(seed)
    h=F.Readout(x.shape[-1])
    opt=torch.optim.AdamW(h.parameters(),lr=2e-4,weight_decay=.05)
    gen=torch.Generator().manual_seed(seed+10)
    batch=32 if same_scenes else 196//looks.shape[1]
    for _ in range(700):
        idx=torch.randint(len(x),(batch,),generator=gen)
        pred=h(selected[idx])
        centred=pred-pred.mean(1,keepdim=True)
        loss=(centred-labels[idx]).square().mean()
        if objective=="policy":
            full=h((x[idx].float()-mu)/std).sum(-1)
            prob=(full/.125).softmax(1).gather(1,looks[idx])
            target=labels[idx].sum(-1)
            # Finite-population covariance with an unbiased denominator for
            # uniformly sampled looks, and an exact full-window softmax.
            value=(prob*target).sum(1)*(full.shape[1]-1)/(looks.shape[1]-1)
            loss=loss-.10*value.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(),1.)
        opt.step()
    return h.eval()


def main():
    torch.set_num_threads(2)
    raw,x,scale=S.load()
    OUT.mkdir(exist_ok=True)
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
    results={}
    arms=((490,4),(196,10),(40,49),(40,4),(40,10),(490,49))
    if "policy" in ARGS:
        arms=((490,4),(196,10),(40,49))
    teacher_budget="gpu_budget" in ARGS
    if teacher_budget:
        timings=json.loads((OUT/"shared_teacher.json").read_text())
        cost={k:np.median([z["reference"] for z in timings if z["n"]==k]) for k in (4,10,49)}
        arms=tuple((int(490*cost[4]/cost[k]),k) for k in (4,10,49))
    same_scenes="scene_batch" in ARGS
    for seed in SEEDS:
        choose=scenes(raw["train"],seed)
        gen=torch.Generator().manual_seed(seed+23)
        windows=torch.rand(y.shape[:2],generator=gen).argsort(-1)
        for n,k in arms:
            ix=choose(n)
            obj="policy" if "policy" in ARGS else "regression"
            mode=f"{obj}_scene_batch" if same_scenes else ("policy_corrected" if obj=="policy" else obj)
            if teacher_budget:
                mode="gpu_budget"
            h=fit(src[ix],y[ix],windows[ix,:k],scale,m,s,seed,obj,same_scenes)
            q=policy(F.predictions(x["dev"],h,m,s))
            metrics=F.summaries(q,dev["value"][:,:,[0,2]],{"original":baseline,"chooser":raw["dev"]["chooser"]},dev["rows"])
            key=f"{seed}/{n}/{k}"
            results[key]=dict(looks=k,scenes=n,negatives=int((raw["train"]["rows"][ix,3]>0).sum()),
                              labels=n*k,metrics=metrics)
            print(key,metrics["natural"]["original"][1],metrics["negative"]["original"][0],flush=True)
            (OUT/f"{mode}.json").write_text(json.dumps(results,indent=2)+"\n")
            torch.save(dict(head=h.state_dict(),mean=m,std=s,scale=scale),OUT/f"{mode}_{seed}_{n}_{k}.pt")


if __name__=="__main__":
    main()
