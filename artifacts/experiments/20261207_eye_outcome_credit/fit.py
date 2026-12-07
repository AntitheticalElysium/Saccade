"""Fit paired reward-only and joint-outcome corrections to the same frozen eye."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from saccade import gaze_rollout as GR

from .collect import RUN, write

MARGIN = float(-np.log(.99))
ALPHAS = (0., .001, .003, .01, .03, .1, .3, 1.)


def center(x):
    return x - x.mean(1, keepdim=True)


def reference(saved):
    net = GR.Head(len(saved["mean"])).eval().requires_grad_(False)
    net.load_state_dict(saved["head"])
    return net


def signals(saved, net, tape):
    z = (tape["x"].float() - saved["mean"]) / saved["std"]
    p = net(z)
    h = net.net[:2](z)
    return dict(y=tape["y"],rows=tape["rows"],raw=center(z),hidden=center(h),base=p.sum(-1),
                predicted_reward=center(p[...,0])*saved["scale"][0])


def solve(train, target, feature):
    z = train[feature].flatten(0,1).double()
    rhs = center(target).flatten().double()
    gram = z.T @ z / len(z)
    # Regularize directions with little support in the feature tape.
    penalty = (.02*gram.diag().mean()).clamp_min(1e-8)
    w = torch.linalg.solve(gram+penalty*torch.eye(len(gram),dtype=gram.dtype), z.T@rhs/len(z))
    return w.float()


def chances(logits, temp, fraction):
    return fraction*(logits/temp).softmax(-1) + (1-fraction)/logits.shape[-1]


def groups(rows):
    out = {kind: np.array([r[2]==kind for r in rows])
           for kind in ("terminal","near_terminal","ordinary","changed_reward")}
    out["all"] = np.ones(len(rows),bool)
    return out


def paired(x, rows, mask):
    a=np.asarray(x)[mask]
    s=np.array([r[0] for r in rows])[mask]
    ids, rev=np.unique(s,return_inverse=True)
    if not len(ids):
        return None
    sums=np.bincount(rev,weights=a)
    ns=np.bincount(rev)
    b=np.random.default_rng(8127).integers(len(ids),size=(6000,len(ids)))
    y=sums[b].sum(1)/ns[b].sum(1)
    return dict(games=len(ids),frames=len(a),mean=float(a.mean()),
                interval=np.quantile(y,[.025,.975]).tolist())


def point(tape, logits, baseline, temp, fraction):
    y = tape["y"].numpy()
    q = chances(logits,temp,fraction)
    ref = chances(baseline,temp,fraction)
    d = ((q-ref)[...,None].numpy()*y).sum(1)
    uniform=((q-1./q.shape[1])[...,None].numpy()*y).sum(1)
    return {k:dict(reward=float(d[m,0].mean()),continuation=float(d[m,1].mean()),
                   reward_uniform=float(uniform[m,0].mean()),continuation_uniform=float(uniform[m,1].mean()))
            for k,m in groups(tape["rows"]).items() if m.any()}


def select(tape, prediction, temperature):
    scanned=[]
    for alpha in ALPHAS:
        test=point(tape,tape["base"]+alpha*prediction,tape["base"],temperature,.4)
        ordinary=min(test[k]["reward"] for k in ("ordinary","changed_reward"))
        impending=test["near_terminal"]["continuation_uniform"]
        valid = ordinary >= -MARGIN and impending >= -MARGIN
        merit=test["terminal"]["continuation"]+test["near_terminal"]["continuation"]
        scanned.append(dict(alpha=alpha,eligible=valid,scores=test,merit=merit))
    return max((r for r in scanned if r["eligible"]),key=lambda a:a["merit"],default=scanned[0]),scanned


def inspect(tape, logits, base, temperature, fraction):
    y=tape["y"].numpy()
    p=chances(logits,temperature,fraction).numpy()
    old=chances(base,temperature,fraction).numpy()
    out={}
    for key,q in (("versus_uniform",np.full_like(p,1./p.shape[1])),("versus_incumbent",old)):
        diff=((p-q)[...,None]*y).sum(1)
        out[key]={k:{"reward":paired(diff[:,0],tape["rows"],m),
                     "continuation":paired(diff[:,1],tape["rows"],m),
                     "joint":paired(diff.sum(1),tape["rows"],m)}
                  for k,m in groups(tape["rows"]).items()}
    return out


@torch.inference_mode()
def run(domain):
    folder=RUN/domain
    saved=torch.load(folder/"reference.pt",map_location="cpu",weights_only=True)
    net=reference(saved)
    tables=[torch.load(folder/(k+".pt"),map_location="cpu",weights_only=True) for k in ("train","monitor","dev")]
    assert all(t["digest"]==saved["digest"] for t in tables)
    assert all(not ({r[0] for r in t["rows"]}&{r[0] for r in s["rows"]})
               for i,t in enumerate(tables) for s in tables[i+1:])
    train,cal,dev=(signals(saved,net,t) for t in tables)
    rng=np.random.default_rng(83)
    shuffled=torch.from_numpy(np.stack([rng.permutation(train["y"].shape[1]) for _ in train["rows"]]))
    r, c=train["y"].unbind(-1)
    targets={
        "reward_only":r-train["predicted_reward"],
        "visual_plus_joint":r+c-train["predicted_reward"],
        "append_continuation":c,
        "shuffled_continuation":r+c.gather(1,shuffled)-train["predicted_reward"],
    }
    report=dict(reference_version=saved["version"],world_sha256=saved["digest"],
                splits=[{k:int(m.sum()) for k,m in groups(t["rows"]).items()} for t in tables],
                incumbent={str(q):inspect(dev,dev["base"],dev["base"],saved["temperature"],q) for q in (.4,.8)},
                calibration={},models={})
    for name,y in targets.items():
        w=solve(train,y,"hidden")
        selected, scanned=select(cal,(cal["hidden"]@w)/saved["scale"][0],saved["temperature"])
        alpha=selected["alpha"]
        logits=dev["base"]+alpha*(dev["hidden"]@w)/saved["scale"][0]
        report["calibration"][name]={"selected":selected,"grid":scanned}
        report["models"][name]={str(q):inspect(dev,logits,dev["base"],saved["temperature"],q) for q in (.4,.8)}
        # Fold the learned correction into the existing reward output. No extra head at inference.
        weights={k:v.clone() for k,v in net.state_dict().items()}
        weights["net.2.weight"][0]+=alpha*w/saved["scale"][0]
        candidate={**saved,"head":weights,"alpha":alpha}
        check=reference(candidate)
        exact=check((tables[2]["x"].float()-saved["mean"])/saved["std"]).sum(-1)
        torch.testing.assert_close(center(exact),center(logits),atol=2.e-5,rtol=2.e-5)
        write(folder/(name+".pt"),candidate)
        print(domain,name,alpha,{k:v["continuation"]["mean"] for k,v in
                                report["models"][name]["0.4"]["versus_incumbent"].items()},flush=True)
    (folder/"results.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain",choices=("pacman","craftax"))
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.domain)


if __name__=="__main__":
    main()
