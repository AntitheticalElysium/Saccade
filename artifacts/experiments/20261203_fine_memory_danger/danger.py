"""Paired danger identification and native reward use on archived real histories."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

R = importlib.import_module("artifacts.experiments.20261203_mamba_credit.retention")
N = R.N
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
DEPTH = 3


def labels(tape, split):
    root = N.E.ROOT / "artifacts/eda/s0"
    with np.load(root/f"s0_{split}_labels.npz") as data:
        loc = {(a,b):i for i,(a,b) in enumerate(zip(data["ep_shard"],data["ep_slot"]))}
        e = np.array([loc[tuple(row)] for row in tape["source"]])[tape["ep"].numpy()]
        t = tape["ts"].numpy()
        s = np.r_[0,np.cumsum(data["ep_T"]+1)]
        a = np.r_[0,np.cumsum(data["ep_T"])]
        at = s[e] + t
        here = data["s_pos"][at].astype(np.int32)
        mask = np.zeros((len(t),81),bool)
        all_mob = np.zeros_like(mask)
        for k in ("zombies","cows","skeletons","arrows"):
            off = data[f"s_{k}_p"][at].astype(np.int32)-here[:,None]
            keep = data[f"s_{k}_m"][at] & (np.abs(off[...,0])<=3) & (np.abs(off[...,1])<=4)
            r,q = np.nonzero(keep)
            cells = off[r,q]+[3,4]
            all_mob[r,cells[:,0]*9+cells[:,1]] = True
            if k in ("zombies","skeletons"):
                mask[r,cells[:,0]*9+cells[:,1]] = True
        body = data["s_body"]
        drop = body[at[:,None]+np.arange(1,DEPTH+1),0].min(1)<body[at,0]
        return {k:torch.from_numpy(v) for k,v in dict(
            hostile=np.take_along_axis(mask,tape["cells"].numpy(),axis=1),
            any_crop=np.take_along_axis(all_mob,tape["cells"].numpy(),axis=1).any(1),
            drop=drop, drop_next=body[at+1,0]<body[at,0], reward=data["t_reward"][a[e]+t],
            action=data["t_action"][a[e]+t], night=data["s_light"][at]<.5).items()}


def load(split):
    tape = torch.load(N.C.OUT/f"{split}.pt",map_location="cpu",mmap=True,weights_only=True)
    path = R.OUT/("baseline_train.npz" if split=="train" else "baseline.npz")
    with np.load(path) as z:
        vals = {k:torch.from_numpy(z[k]) for k in ("g","embed","corrected","predicted","periphery","lighting")}
    return tape, vals, labels(tape,split)


def fit(x, y, test, seed, balanced):
    mu = x.mean((0,1))
    sd = x.std((0,1)).clamp_min(.015)
    x = (x-mu)/sd
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,1))
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.03)
    yy = y.float()[:,None]
    rate = float(yy.mean())
    assert 0<rate<1
    weight = torch.where(y,.5/rate,.5/(1-rate)) if balanced else torch.ones_like(y).float()
    gen = torch.Generator().manual_seed(seed+1)
    for _ in range(300):
        i = torch.randint(len(x),(384,),generator=gen)
        opt.zero_grad(set_to_none=True)
        p = head(x[i]).squeeze(-1)
        loss = (F.binary_cross_entropy_with_logits(p,yy[i].expand_as(p),reduction="none")*weight[i,None]).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.cat([head((a-mu)/sd).squeeze(-1) for a in test.split(768)])


def risk_x(tape,z,kind, perm=None):
    b = z["predicted"]
    if perm is not None:
        b = b[perm]
    p = z["periphery"].flatten(1)
    loc = tape["cells"][:,4,None].float()/80
    base = torch.cat([p,z["lighting"],loc],-1)[:,None].expand(-1,2,-1)
    if kind=="raw":
        added = torch.cat([z["predicted"][:,1:2].expand(-1,2,-1),z["g"].flatten(2)],-1)
    else:
        added = b
    return torch.cat([base,added],-1)


def permute(labels,tape):
    ep = tape["ep"].numpy()
    rng = np.random.default_rng(120353)
    target = np.arange(len(ep))
    for night in (False,True):
        for a in labels["action"].unique().tolist():
            sel = np.flatnonzero((labels["night"].numpy()==night)&(labels["action"].numpy()==a))
            eligible = ep[sel,None] != ep[None,sel]
            good = eligible.any(1)
            for j in np.flatnonzero(good):
                target[sel[j]] = rng.choice(sel[eligible[j]])
    valid = target != np.arange(len(ep))
    assert np.all(ep[target[valid]]!=ep[valid])
    return target,valid


def nll(logits, truth):
    return F.binary_cross_entropy_with_logits(logits,truth[:,None].float().expand_as(logits),reduction="none").numpy()


def run():
    torch.set_num_threads(3)
    tr, x, lab = load("train")
    te, z, dev = load("dev")
    stage = "g"
    use = (tr["cells"]<63).flatten()
    xpos = R.features(tr,x,stage)[use]
    tests = R.features(te,z,stage)
    witnesses = torch.stack([fit(xpos,lab["hostile"].flatten()[use],tests,s,True) for s in (120350,120351)])
    prediction = (witnesses >= 0).reshape(2,-1,9,2)
    enemy = dev["hostile"] & (te["cells"]<63)
    new = (prediction[:,:,:,0].all(0)&(~prediction[:,:,:,1]).all(0)&enemy).any(1).numpy()
    already = (prediction[:,:,:,1].all(0)&enemy).any(1).numpy()
    surprise = dev["night"].numpy() & new
    readable = dev["night"].numpy() & already & ~new
    card = dev["night"].numpy() & enemy.any(1).numpy()
    ages = (te["cells"]//9-3).abs()+(te["cells"]%9-4).abs()
    near = (enemy & (ages<=3)).any(1).numpy()
    panel = R.P.Panel(te["ep"].numpy())
    natural = te["kind"].numpy()==0
    masks = {"night_qualified":surprise,"qualified_near":surprise&near,"night_readable":readable,
             "night_hostile":card,"natural":natural,"natural_night":natural&dev["night"].numpy()}
    final = {name:dict(n=int(m.sum()),episodes=int(te["ep"][m].unique().numel()),
                       health_loss3=int(dev["drop"][m].sum()),health_loss1=int(dev["drop_next"][m].sum()))
             for name,m in masks.items()}
    perm, moved = permute(dev,te)
    logits_c = {}
    for mode in ("raw","belief"):
        inp = risk_x(te,z,mode)
        x_fit = risk_x(tr,x,mode)
        if mode=="belief":
            inp = torch.cat([inp,risk_x(te,z,mode,perm)])
        lp = fit(x_fit,lab["drop"],inp,120355,False)
        risk = nll(lp[:len(te["ep"])],dev["drop"])
        logits_c[mode] = risk
        for name,m in masks.items():
            final[name][f"health_{mode}"] = panel.paired(*risk.T,m)
            if mode=="belief":
                bad = nll(lp[len(te["ep"]):],dev["drop"])
                final[name]["health_mismatched"] = panel.paired(risk[:,0],bad[:,0], m&moved)

    model,_,_ = N.E.load("start")
    with torch.no_grad():
        b = z["predicted"]
        logits = model.outcome.bin_logp(model.outcome.features(b,None))
        true_bin = model.outcome.bin_of(dev["reward"].float())
        score = -logits.gather(-1,true_bin[:,None,None].expand(-1,2,1))[...,0]
        neg = model.outcome.bin_value < -.025
        risk_n = logits[...,neg].logsumexp(-1).exp()
    for name,m in masks.items():
        if not m.any():
            continue
        out = final[name]
        out["reward_pair"] = panel.paired(*score.numpy().T,m)
        out["reward_mismatched"] = panel.paired(score[:,0].numpy(),(-logits[perm,0,true_bin]).numpy(),m&moved)
        out["risk_neg_shift"] = panel.mean((risk_n[:,0]-risk_n[:,1]).numpy(),m)
        out["negative_reward"] = int((dev["reward"][m]<-.025).sum())
        for mode in ("embed","corrected","predicted"):
            a = z[mode]
            out[f"{mode}_l2"] = panel.mean((a[:,0]-a[:,1]).norm(dim=-1).numpy(),m)

    pos = {(int(e),int(t)):i for i,(e,t,kind) in enumerate(zip(te["ep"],te["ts"],te["kind"]))
           if int(kind)==0 and not dev["any_crop"][i] and bool((te["cells"][i]<63).all())}
    for label,m in (("qualified",surprise),("readable",readable)):
        same = [(i,pos[(int(te["ep"][i]),int(te["ts"][i]))]) for i in np.flatnonzero(m & ~natural)
                if (int(te["ep"][i]),int(te["ts"][i])) in pos]
        if same:
            ai, bi = np.asarray(same).T
            mask = np.zeros(len(natural),bool)
            mask[ai] = True
            landed = {k:(z[k][:,0]-z[k][:,1]).norm(dim=-1).numpy() for k in ("corrected","predicted")}
            final[f"{label}_vs_empty"] = dict(n=len(ai))
            for key,l in landed.items():
                other = l.copy()
                other[ai] = l[bi]
                final[f"{label}_vs_empty"][key] = panel.paired(other,l,mask)
    (OUT/"danger.json").write_text(json.dumps(final,indent=2)+"\n")
    print(json.dumps({k:{f:v for f,v in y.items() if f in ("n","health_loss3","predicted_l2","risk_neg_shift")}
                      for k,y in final.items()},indent=2),flush=True)


if __name__=="__main__":
    run()
