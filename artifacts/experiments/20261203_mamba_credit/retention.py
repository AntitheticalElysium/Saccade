"""Held-out source-creature readers. Labels are confined to this diagnostic."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N = importlib.import_module("artifacts.experiments.20261203_mamba_credit.run_native")
P = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
OUT = Path(__file__).resolve().parent / "run"
KINDS = ("zombies", "cows", "skeletons", "arrows")


def label_targets(tape, split):
    where = N.E.ROOT / "artifacts/eda/s0" / f"s0_{split}_labels.npz"
    with np.load(where) as data:
        loc = {(a,b):i for i,(a,b) in enumerate(zip(data["ep_shard"],data["ep_slot"]))}
        off = np.r_[0,np.cumsum(data["ep_T"]+1)]
        i = np.asarray([off[loc[tuple(row)]] for row in tape["source"]])[tape["ep"].numpy()] + tape["ts"].numpy()
        current = data["s_pos"][i].astype(np.int32)
        occ = np.zeros((len(i),81),bool)
        for k in KINDS:
            off = data[f"s_{k}_p"][i].astype(np.int32) - current[:,None]
            keep = data[f"s_{k}_m"][i] & (np.abs(off[...,0])<=3) & (np.abs(off[...,1])<=4)
            r,q = np.nonzero(keep)
            cell = off[r,q] + [3,4]
            occ[r,cell[:,0]*9+cell[:,1]] = True
    return torch.from_numpy(np.take_along_axis(occ,tape["cells"].numpy(),axis=1))


def load(split, fusion):
    tape = torch.load(N.C.OUT/f"{split}.pt", map_location="cpu", mmap=True, weights_only=True)
    feature_file = OUT/("baseline_train.npz" if split=="train" else "baseline.npz")
    with np.load(feature_file) as z:
        vals = {k:torch.from_numpy(z[k]) for k in ("g","embed","corrected","predicted","periphery","lighting")}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        source = torch.cat((vals["periphery"][:,None].expand(-1,2,-1,-1),vals["g"],
                            vals["lighting"][:,None,None].expand(-1,2,9,-1)), -1)
        vals["fusion"] = N.M.out_map(fusion.net(source), fusion.clamp).float()
    return tape, vals, label_targets(tape,split)


def features(tape, state, mode):
    num = len(tape["ep"])
    cells = tape["cells"]
    rr = torch.arange(9)[None].expand(num,-1)
    coords = torch.stack((cells//9/4.-1, cells%9/4.-1, rr//3-1., rr%3-1.),-1)
    base = torch.cat((state["periphery"], state["lighting"][:,None].expand(-1,9,-1),coords,
                      state["predicted"][:,1,None].expand(-1,9,-1)), -1)
    z = state[mode]
    if mode in ("g", "fusion"):
        z = F.pad(z,(0,256-z.shape[-1]))
    else:
        z = z[:,:,None].expand(-1,-1,9,-1)
    return torch.cat((base[:,None].expand(-1,2,-1,-1),z),-1).transpose(1,2).flatten(0,1)


def fit(x, y, weight, vx):
    mu, sig = x.mean((0,1)), x.std((0,1)).clamp_min(.015)
    x = (x-mu)/sig
    torch.manual_seed(120339)
    head = nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,1))
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.025)
    y = y[:,None].float()
    rng = torch.Generator().manual_seed(120340)
    for _ in range(300):
        idx = torch.randint(len(x),(512,),generator=rng)
        opt.zero_grad(set_to_none=True)
        pred = head(x[idx]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(pred,y[idx].expand_as(pred),reduction="none")
        (loss*weight[idx,None]).mean().backward()
        opt.step()
    with torch.no_grad():
        return torch.cat([head((z-mu)/sig).squeeze(-1) for z in vx.split(2048)])


def run():
    torch.set_num_threads(3)
    model, _, _ = N.E.load("start")
    fusion = model.belief.spatial_fusion
    t,s,ty = load("train",fusion)
    d,v,dy = load("dev",fusion)
    keep = (t["cells"]<63).reshape(-1)
    yy = ty.reshape(-1)[keep]
    rate = yy.float().mean()
    weight = torch.where(yy,.5/rate,.5/(1-rate))
    dev_cells = (d["cells"]<63).reshape(-1)
    labels = dy.flatten()
    night = d["night"][:,None].expand(-1,9).flatten()
    ep = d["ep"][:,None].expand(-1,9).flatten().numpy()
    panel = P.Panel(ep)
    out = {}
    for mode in ("g","fusion","embed","corrected","predicted"):
        pred = fit(features(t,s,mode)[keep], yy, weight, features(d,v,mode))
        loss = F.binary_cross_entropy_with_logits(pred,labels[:,None].float().expand_as(pred),reduction="none")
        metrics = {}
        for group, m in (("night_occupied",night & labels),("night_empty",night & ~labels),
                         ("night_uniform_occupied",night & labels & (d["kind"]==0)[:,None].expand(-1,9).flatten())):
            mask = (m & dev_cells).numpy()
            a,b = loss.numpy().T
            metrics[group] = panel.paired(a,b,mask)
        out[mode] = metrics
        print(mode,json.dumps(metrics),flush=True)
    (OUT/"retention.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    run()
