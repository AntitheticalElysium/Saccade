"""Last-layer updates constrained on the existing broad credit tape."""
import copy
import json
import numpy as np
import torch
from torch.nn import functional as F

from .split_head import DEV,D,L,OUT,R,V,broad,evaluate,fresh_sites


@torch.no_grad()
def sufficient_statistics(head,rows):
    hidden=head.net.net[:-1]
    stats=[]
    for j in (0,1):
        total=0
        gram=torch.zeros(96,96,device=DEV,dtype=torch.float64)
        rhs=torch.zeros(96,device=DEV,dtype=torch.float64)
        weight=head.net.net[-1].weight[j].double()
        for x,y in zip(rows[j].split(64),rows[j+2].split(64)):
            h=hidden((x.to(DEV).float()-head.mean)/head.std)
            q=(h-h.mean(1,keepdim=True)).reshape(-1,96).double()
            z=y.to(DEV).double()
            z=((z-z.mean(1,keepdim=True))/head.scale[j]).flatten()
            gram+=q.T@q
            rhs+=q.T@(z-q@weight)
            total+=len(q)
        stats.append((gram/total,rhs/total))
    return stats


@torch.no_grad()
def fit(head,fresh,anchor,scale):
    copy_head=copy.deepcopy(head)
    for j,((gram,rhs),(old,_)) in enumerate(zip(fresh,anchor)):
        damping=torch.eye(96,device=DEV,dtype=gram.dtype)*.0001
        residual=torch.linalg.solve(gram+scale*old+damping,rhs)
        copy_head.net.net[-1].weight[j].add_(residual.float())
    return copy_head


def panels(cfg):
    unwanted=set()
    for path in (OUT/"final_rows.npz",OUT/"split_natural_rows.npz",OUT/"split_event_rows.npz"):
        with np.load(path) as d:
            key="sources" if "sources" in d else "source"
            unwanted.update(map(tuple,d[key]))
    for path in V.OUT.glob("*.npz"):
        with np.load(path) as d:
            if "sources" in d:
                unwanted.update(map(tuple,d["sources"]))
    preflight=OUT.parents[1]/"20261205_ap1_canonical_preflight/run/rare_guard_rows.npz"
    with np.load(preflight) as d:
        unwanted.update(map(tuple,d["sources"]))
    with np.load(L.B.OUT/"dev.npz") as d:
        unwanted.update(map(tuple,d["sources"]))
    splits=R.D.load_split(cfg)
    all_=[e for k in ("final","dev","monitor") for e in splits[k]
          if e.T>=246 and R.episode_id(e) not in unwanted]
    rng=np.random.default_rng(121713)
    new=[all_[i] for i in rng.permutation(len(all_))]
    natural=new[:48]
    event,anchors=[],[]
    for e in new[48:]:
        rew=R.D.episode_fields(e)["rewards"].numpy()
        ok=np.flatnonzero(rew[48:236]<R.RISK)+48
        if len(ok):
            event.append(e)
            anchors.append(int(rng.choice(ok)))
        if len(event)==128:
            break
    t=np.asarray(anchors)
    assert len(t)>=80
    yield "natural",natural,rng.integers(16,112,size=len(natural)),np.full(len(natural),-1),64
    yield "event",event,t-24,t,32


def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    head=L.load_head(OUT/"head_49_49_120501.pt")
    source=broad(head)
    eps,st,_=fresh_sites(cfg)
    fresh=L.collect(model,cfg,teacher,eps,st,[head],[.8],(True,),121638)[0]
    print("fresh",len(fresh[0]),flush=True)
    new=sufficient_statistics(head,fresh)
    old=sufficient_statistics(head,source)
    raw=np.load(L.B.OUT/"val.npz")
    x=np.load(D.OUT/"d8_empty_val.npy")[:,:,:len(head.mean)].copy()
    vals=raw["value"]
    sig=raw["rows"][:,3]>0
    nat=raw["rows"][:,2]>0
    pred=lambda h:D.F.policy(D.F.predictions(x,h.net.cpu(),h.mean.cpu(),h.std.cpu()),"joint",.125).numpy()
    baseline=pred(head)
    head.net.to(DEV)
    options={}
    candidates={}
    for strength in (0,1,4,16,64):
        h=fit(head,new,old,strength)
        p=pred(h)
        h.net.to(DEV)
        d=(vals*(p-baseline)[...,None]).sum(1)
        scores=[float(d[nat,1].mean()),float(d[sig,0].mean())]
        options[strength]=scores
        candidates[strength]=h
    viable=[k for k,(v,r) in options.items() if k and v>=0 and r>=0]
    chosen=max(viable,key=lambda k:options[k][0]) if viable else 64
    (OUT/"ridge_val.json").write_text(json.dumps(dict(scores=options,chosen=chosen,qualified=bool(viable)),indent=2)+"\n")
    print("validation",options,chosen,bool(viable),flush=True)
    original=L.load_head(L.B.OUT/"head_120501.pt")
    evaluate(model,cfg,teacher,[original,head,candidates[0],candidates[chosen]],
             ["original","bootstrap","unconstrained","anchored"],panels,"anchored")
    g=candidates[chosen]
    torch.save(dict(head=g.net.state_dict(),mean=g.mean,std=g.std,scale=g.scale),OUT/"head_anchored.pt")


if __name__=="__main__":
    main()
