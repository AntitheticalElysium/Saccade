"""Fit a one-look scorer against centered frozen post-look log scores."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

P = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse").Panel
OUT = Path(__file__).resolve().parent / "run"
WEIGHTS = {"reward": (1.,0.), "visual": (0.,1.), "joint": (1.,1.)}
FLOOR = .2


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def policy(pred, name, temp):
    w=torch.as_tensor(WEIGHTS[name],device=pred.device,dtype=pred.dtype)
    return (1-FLOOR)*((pred@w)/temp).softmax(-1)+FLOOR/pred.shape[-2]


def fixed(w):
    p=np.full(49,FLOOR/49)
    p[w]+=1-FLOOR
    return p


def train(data,seed,pairs_only=False):
    x=torch.from_numpy(data["features"])
    xmu=x.float().mean((0,1))
    xs=x.float().std((0,1)).clamp_min(.02)
    y=torch.from_numpy(data["value"])
    if pairs_only:
        rng=torch.Generator().manual_seed(seed+23)
        n,w=y.shape[:2]
        a=torch.randint(w,(n,),generator=rng)
        b=(a+torch.randint(1,w,(n,),generator=rng))%w
        rows=torch.arange(n)[:,None]
        slots=torch.stack((a,b),1)
        x=x[rows,slots]
        y=y[rows,slots]
        scale=((y[:,0]-y[:,1]).square().mean(0)*(w-1)/(2*w)).sqrt().clamp_min(1e-6)
        y=y[:,0]-y[:,1]
    else:
        y=y-y.mean(1,keepdim=True)
        scale=y.square().mean((0,1)).sqrt().clamp_min(1e-6)
    y=y/scale
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+10)
    head=Readout(x.shape[-1])
    opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.05)
    for update in range(700):
        i=torch.randint(len(y),(32,),generator=rng)
        pred=head((x[i].float()-xmu)/xs)
        score=pred[:,0]-pred[:,1] if pairs_only else pred-pred.mean(1,keepdim=True)
        loss=(score-y[i]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        opt.step()
    return head.eval(),xmu,xs,scale


@torch.no_grad()
def predictions(x,head,mu,std):
    return torch.cat([head((part.float()-mu)/std) for part in torch.from_numpy(x).split(96)])


def summaries(u,v,baselines,rows):
    out={}
    for name,mask in (("natural",rows[:,2].astype(bool)),("negative",rows[:,3].astype(bool))):
        if not mask.any():
            continue
        ep=rows[mask,0]
        boot=P(ep)
        values=v[mask]
        mix=u[mask]
        policy_value=(values*mix[:,:,None]).sum(1)
        out[name]={"n":int(mask.sum()),"episodes":int(len(np.unique(ep))),
                   "negative":int(rows[mask,3].sum()),
                   "score":policy_value.mean(0).tolist(),
                   "largest_marginal":float(mix.mean(0).max()),
                   "argmax_modes":int(len(np.unique(mix.argmax(1))))}
        other={k:(b[mask] if b.ndim==2 else b) for k,b in baselines.items()}
        other["same_frequencies"]=mix.mean(0)
        for n,b in other.items():
            delta=policy_value-(values*np.broadcast_to(b,mix.shape)[:,:,None]).sum(1)
            out[name][n]=[boot.mean(g,np.ones(len(ep),bool)) for g in delta.T]
    return out


def select(val,yp,scale):
    keep=val["rows"][:,2].astype(bool)
    values=val["value"][keep]
    out={}
    for name,f in WEIGHTS.items():
        scalar=values@(np.asarray(f)/scale.numpy())
        which=int(scalar.mean(0).argmax())
        def gain(t):
            return (scalar*policy(yp[keep],name,t).numpy()).sum(1).mean()
        t=max((.125,.25,.5,1.,2.,4.),key=gain)
        out[name]={"fixed":which,"temp":t}
    return out


def run(pairs_only):
    torch.set_num_threads(2)
    data=[dict(np.load(OUT/f"{s}.npz")) for s in ("train","val","dev")]
    assert all(not (set(map(tuple,a["sources"]))&set(map(tuple,b["sources"])))
               for i,a in enumerate(data) for b in data[i+1:])
    train_data,val,dev=data
    result={}
    suffix="_pairs" if pairs_only else ""
    for seed in (120501,120502):
        head,mu,std,scale=train(train_data,seed,pairs_only)
        pv,pt=[predictions(d["features"],head,mu,std) for d in (val,dev)]
        sel=select(val,pv,scale)
        y=dev["value"]
        ctr=lambda x:x-x.mean(1,keepdims=True)
        a,b=ctr(pt.numpy()),ctr(y/scale.numpy())
        natural=dev["rows"][:,2].astype(bool)
        corr=[float(np.corrcoef(a[natural,:,i].ravel(),b[natural,:,i].ravel())[0,1]) for i in range(2)]
        record={"scales":scale.tolist(),"natural_centered_correlation":corr,"validation":sel}
        base={"uniform":np.full(49,1/49),"chooser":dev["chooser"]}
        base.update({f"fixed_{k}":fixed(m["fixed"]) for k,m in sel.items()})
        for k,m in sel.items():
            p=policy(pt,k,m["temp"]).numpy()
            record[k]=summaries(p,y,base,dev["rows"])
            best=(y@(np.asarray(WEIGHTS[k])/scale.numpy())).argmax(1)
            record["hindsight_"+k]=summaries(np.stack([fixed(w) for w in best]),y,base,dev["rows"])
        result[str(seed)]=record
        torch.save(dict(head=head.state_dict(),mean=mu,std=std,select=sel,scale=scale),
                   OUT/f"head_{seed}{suffix}.pt")
        print(seed,"scales",scale.tolist(),"correlation",corr,"validation",sel,flush=True)
        for k in ("reward","visual","joint"):
            print(k,record[k]["natural"],flush=True)
    (OUT/f"fit{suffix}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pairs",action="store_true")
    run(parser.parse_args().pairs)
