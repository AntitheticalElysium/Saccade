"""Aggregate fixed-tape effects without treating four seeds as new episodes."""
from pathlib import Path
import json

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
TAPE=HERE.parent/"20261203_predictive_look"/"run"


def main():
    source=np.load(TAPE/"dev_full.npz")
    train=np.load(TAPE/"train.npz")["rows"]
    labels=source["value"][:,:,[0,2]]
    rows=source["rows"]
    ep=rows[:,0]
    n=len(np.unique(ep))
    draw=np.random.default_rng(120552).integers(n,size=(4096,n))
    w=np.stack([np.bincount(q,minlength=n) for q in draw])[:,ep]
    result={}
    four={}
    natural=train[:,2].astype(bool)
    matched=np.random.default_rng(120561).choice(len(train),size=int(natural.sum()),replace=False)
    for cohort,ids in (("all",slice(None)),("regular",natural),("matched",matched)):
        suffix="" if cohort=="all" else f"_{cohort}"
        samples=train[ids]
        rec=dict(train_requests=len(samples),train_negative=int(samples[:,3].sum()),scores={})
        for k in (2,4,8,49):
            policies=np.stack([np.load(OUT/f"policy_{seed}_{k}{suffix}.npy") for seed in range(120501,120505)])
            delta=(labels[None]*(policies-source["chooser"])[...,None]).sum(2)
            v=delta.mean(0)
            if k==4:
                four[cohort]=(policies-source["chooser"]).mean(0)
            arms={}
            for name,ch,mask in (("regular_visual",1,rows[:,2]>0),("negative_reward",0,rows[:,3]>0),
                                 ("regular_reward",0,rows[:,2]>0)):
                ratio=(w[:,mask]@v[mask,ch])/w[:,mask].sum(1)
                arms[name]=dict(n=int(mask.sum()),mean=float(v[mask,ch].mean()),
                                interval=np.quantile(ratio,[.025,.975]).tolist(),
                                seed_values=delta[:,mask,ch].mean(1).tolist())
            rec["scores"][k]=arms
        result[cohort]=rec
    paired=(labels*(four["matched"]-four["regular"])[...,None]).sum(1)
    mask=rows[:,3]>0
    delta=paired[mask,0]
    draws=(w[:,mask]@delta)/w[:,mask].sum(1)
    result["matched_minus_regular_four_negative"]=dict(mean=float(delta.mean()),
                                                      interval=np.quantile(draws,[.025,.975]).tolist())
    (OUT/"aggregated.json").write_text(json.dumps(result,indent=2)+"\n")
    for k,row in result.items():
        if "scores" not in row:
            print(k,row)
            continue
        print(k,row["train_requests"],row["train_negative"])
        for n,a in row["scores"].items():
            print(n,[(round(a[q]["mean"],6),[round(i,6) for i in a[q]["interval"]])
                     for q in ("regular_visual","negative_reward")])


if __name__=="__main__":
    main()
