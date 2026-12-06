"""Price prediction supervision on fixed features and paired future labels."""
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ARGS = sys.argv[1:]
D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")
F = D.F
OUT = Path(__file__).resolve().parent / "run"
SEEDS = (120501, 120502, 120503, 120504)
ALTS = (2, 4, 8, 49)


def load():
    ck = torch.load(D.B.OUT / "head_120501.pt", map_location="cpu", weights_only=True)
    n = len(ck["mean"])
    data = {k: dict(np.load(D.B.OUT/f"{k}.npz")) for k in ("train", "val", "dev", "dev_full")}
    feat = {k: np.load(D.OUT/f"d8_empty_{k}.npy")[:, :, :n].copy() for k in ("train", "val", "dev")}
    full = data["dev_full"]
    dev = data["dev"]
    np.testing.assert_array_equal(full["rows"][:,:4], dev["rows"][:,:4])
    np.testing.assert_array_equal(full["sources"], dev["sources"])
    return data,feat,ck["scale"]


def fit(x, credit, seed, scale, order):
    mu = x.float().mean((0, 1))
    std = x.float().std((0, 1)).clamp_min(.02)
    labels = credit.gather(1, order[:, :, None].expand(-1, -1, 2))
    labels = (labels - labels.mean(1, keepdim=True)) / scale
    selected = x.gather(1, order[:, :, None].expand(-1, -1, x.shape[-1]))
    torch.manual_seed(seed)
    head = F.Readout(x.shape[-1])
    opt = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=.05)
    rng = torch.Generator().manual_seed(seed + 10)
    start = time.perf_counter()
    for _ in range(700):
        rows = torch.randint(len(x), (32,), generator=rng)
        pred = head((selected[rows].float() - mu) / std)
        loss = ((pred - pred.mean(1,keepdim=True) - labels[rows]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return head.eval(),mu,std,time.perf_counter()-start


def main(cohort):
    torch.set_num_threads(2)
    old,x,scale = load()
    data=torch.from_numpy(x["train"])
    labels=torch.from_numpy(old["train"]["value"])
    regular=old["train"]["rows"][:,2].astype(bool)
    if cohort!="all":
        keep=regular
        if cohort=="matched":
            keep=np.random.default_rng(120561).choice(len(regular),size=int(regular.sum()),replace=False)
        print(cohort,len(data[keep]),int(old["train"]["rows"][keep,3].sum()),flush=True)
        data,labels=data[keep],labels[keep]
    result={}
    full=old["dev_full"].copy()
    full["value"]=full["value"][:,:,[0,2]]
    for seed in SEEDS:
        g=torch.Generator().manual_seed(seed+23)
        rank=torch.rand(labels.shape[:2],generator=g).argsort(-1)
        for n in ALTS:
            head,mu,std,seconds = fit(data,labels,seed,scale,rank[:,:n])
            val = F.predictions(x["val"],head,mu,std)
            pred = F.predictions(x["dev"],head,mu,std)
            choice=F.select(old["val"],val,scale)["joint"]
            temp=choice["temp"]
            p=F.policy(pred,"joint",temp).numpy()
            references={"chooser":old["dev"]["chooser"],"uniform":np.full(p.shape[-1],1/p.shape[-1]),
                        "fixed":F.fixed(choice["fixed"])}
            rec=dict(seconds=seconds,temp=temp,
                     first_call=F.summaries(p,old["dev"]["value"],references,old["dev"]["rows"]),
                     fresh_full=F.summaries(p,full["value"],references,full["rows"]))
            result[f"{seed}:{n}"]=rec
            suffix="" if cohort=="all" else f"_{cohort}"
            np.save(OUT/f"policy_{seed}_{n}{suffix}.npy",p)
            print(seed,n,round(seconds,2),temp,rec["fresh_full"]["natural"]["chooser"][1],
                  rec["fresh_full"]["negative"]["chooser"][0],flush=True)
            (OUT/f"supervision{suffix}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main("regular" if "--regular" in ARGS else ("matched" if "--matched" in ARGS else "all"))
