"""Separate omitted continuation labels, event sampling, and four-look teaching."""
import json

import numpy as np
import torch

from .collect import RUN
from .fit import center, inspect, reference, select, signals, solve


def pack(train, rows, indices):
    gather=lambda q:q[rows][torch.arange(len(rows))[:,None],indices]
    return {"hidden":center(gather(train["hidden"])), "y":gather(train["y"]),
            "predicted_reward":center(gather(train["predicted_reward"]))}


@torch.inference_mode()
def domain(name):
    root=RUN/name
    saved=torch.load(root/"reference.pt",map_location="cpu",weights_only=True)
    net=reference(saved)
    raw=[torch.load(root/(k+".pt"),map_location="cpu",weights_only=True) for k in ("train","monitor","dev")]
    a,b,d=[signals(saved,net,v) for v in raw]
    result={}
    for target in ("reward","joint"):
        for mode in ("dense","four","four_no_ends"):
            results=[]
            rows=torch.arange(len(a["y"]))
            if mode=="four_no_ends":
                rows=rows[torch.as_tensor([v[2]!="terminal" for v in a["rows"]])]
            for seed in (185,417,808) if mode!="dense" else (185,):
                gen=np.random.default_rng(seed)
                n=a["y"].shape[1]
                idx=torch.from_numpy(np.stack([gen.permutation(n)[:4] if mode!="dense" else np.arange(n) for _ in rows]))
                x=pack(a,rows,idx)
                r,c=x["y"].unbind(-1)
                if target=="joint":
                    r=r+c
                w=solve(x,r-x["predicted_reward"],"hidden")
                scale=saved["scale"][0]
                cal,_=select(b,b["hidden"]@w/scale,saved["temperature"])
                f=d["base"]+cal["alpha"]*(d["hidden"]@w)/scale
                checks=inspect(d,f,d["base"],saved["temperature"],.4)
                results.append(dict(seed=seed,train_anchors=len(rows),alpha=cal["alpha"],
                                    terminal=checks["versus_incumbent"]["terminal"]["continuation"],
                                    near_terminal=checks["versus_incumbent"]["near_terminal"]["continuation"],
                                    ordinary=checks["versus_incumbent"]["ordinary"]["reward"],
                                    changed=checks["versus_incumbent"]["changed_reward"]["reward"]))
            result[target+"_"+mode]=results
    (root/"label-ablation.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    for k in ("pacman","craftax"):
        s=domain(k)
        print(k,{p:[round(q["terminal"]["mean"],5) for q in v] for p,v in s.items()},flush=True)
