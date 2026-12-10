"""Bound the four-window fitting versus 49-window deployment context with identical labels."""
import copy
import json
from pathlib import Path
from importlib import import_module
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E = import_module("artifacts.experiments.20261208_craftax_eye_only.train")
H = E.ARM.LookHead
TEMP = .125


def read(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def centre(a):
    return a-a.mean(1, keepdim=True)


def prob(logits):
    return (logits.sum(-1)/TEMP).softmax(-1)


def estimate(values, groups):
    a = np.array(values, dtype=float)
    _, ix = np.unique(groups, return_inverse=True)
    count = np.bincount(ix)
    mass = np.bincount(ix, weights=a)
    reps = np.random.default_rng(121092).integers(len(count), size=(4000,len(count)))
    boot = mass[reps].sum(1)/count[reps].sum(1)
    return [float(a.mean()), *np.quantile(boot,[.025,.975]).tolist()]


@torch.no_grad()
def diagnose(head, x, y, groups, dense, draws=64):
    n=len(x)
    gen=torch.Generator().manual_seed(93310)
    full=head(x)
    fs=[]; ss=[]; ts=[]
    rows=torch.arange(n)[:,None]
    for _ in range(draws):
        idx=torch.rand(n,49,generator=gen).argsort(1)[:,:4]
        fs.append(full[rows,idx])
        ss.append(head(x[rows,idx]))
        ts.append(y[rows,idx])
    f,s,t=map(torch.stack,(fs,ss,ts))
    pf,ps=prob(f),prob(s)
    fi,si=f.sum(-1),s.sum(-1)
    i,j=torch.triu_indices(4,4,offset=1)
    test={
        "tv":.5*(pf-ps).abs().sum(-1),
        "modal_flip":(pf.argmax(-1)!=ps.argmax(-1)).float(),
        "pair_reversed":((fi[...,i]-fi[...,j])*(si[...,i]-si[...,j])<0).float().mean(-1),
    }
    t=t-t.mean(2,keepdim=True)
    for k,name in enumerate(("joint","visual") if dense else ("joint",)):
        test["four_minus_full_expected_"+name]=((ps-pf)*t[...,k]).sum(-1)
        test["full_minus_uniform_expected_"+name]=((pf-.25)*t[...,k]).sum(-1)
        if dense:
            test["four_minus_full_centered_mse_"+name]=(
                (s[...,k]-s[...,k].mean(-1,keepdim=True)-t[...,k]).square()
                -(f[...,k]-f[...,k].mean(-1,keepdim=True)-t[...,k]).square()).mean(-1)
    return {k:estimate(v.mean(0),groups) for k,v in test.items()} | {
        "tv_subset_p50_p90_p99":torch.quantile(test["tv"].flatten(),torch.tensor([.5,.9,.99])).tolist()
    }


def normalized(x, mean, std):
    return (x.float()-mean)/std


def random_fit(x,y,dev,seed):
    gen=torch.Generator().manual_seed(seed)
    # Rows from each packet are kept together across the train/eval split.
    order=torch.randperm(38,generator=gen)[:,None]*16+torch.arange(16)
    a,b,c=order[:18].flatten(),order[18:30].flatten(),order[30:].flatten()
    mean=x[a].float().mean((0,1)); std=x[a].float().std((0,1)).clamp_min(.02)
    scale=centre(y[a]).square().mean((0,1)).sqrt().clamp_min(1e-5)
    features=normalized(x,mean,std)
    z=centre(y)/scale
    dx=normalized(dev["x"],mean,std)
    ground=dev["y"].sum(-1)
    torch.manual_seed(seed+1)
    m=H(512)
    def optimizer(mod):
        return torch.optim.AdamW(mod.parameters(),lr=2e-4,weight_decay=.05)
    def loss(pred,targ):
        return (centre(pred)-centre(targ)).square().mean()
    def step(mod,opt,err):
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    opt=optimizer(m)
    for _ in range(700):
        ix=a[torch.randint(len(a),(32,),generator=gen)]
        step(m,opt,loss(m(features[ix]),z[ix]))
    nets={k:copy.deepcopy(m) for k in ("four","full")}
    opts={k:optimizer(mod) for k,mod in nets.items()}
    for o in opts.values():
        o.load_state_dict(copy.deepcopy(opt.state_dict()))
    @torch.no_grad()
    def evaluate():
        scores={k:mod(features[c]) for k,mod in nets.items()}
        pro={k:prob(v) for k,v in scores.items()}
        raw={k:((p-1/49).unsqueeze(-1)*z[c]).sum(1) for k,p in pro.items()}
        mse={k:(centre(v)-z[c]).square().mean(1) for k,v in scores.items()}
        dv={k:((prob(mod(dx))-1/49)*ground).sum(1) for k,mod in nets.items()}
        return dict(bootstrap_credit_diff=(raw["full"]-raw["four"]).mean(0).tolist(),
                    bootstrap_mse_diff=(mse["full"]-mse["four"]).mean(0).tolist(),
                    bootstrap_full_credit=raw["full"].mean(0).tolist(),
                    deployment_tv=float((pro["full"]-pro["four"]).abs().sum(1).mean()*.5),
                    dev_full_minus_four_joint_nats=estimate(dv["full"]-dv["four"],[r[0] for r in dev["rows"]]),
                    dev_four_joint_gain=float(dv["four"].mean()))
    estimates=[]
    # 12 packets of 16 sites per pass, 4 updates per packet. The same scenes
    # receive newly drawn four-window labels for the optional longer exposure.
    for ep in range(4):
        for packet in b.reshape(-1,16):
            idx=torch.rand(16,49,generator=gen).argsort(1)[:,:4]
            sub=features[packet[:,None],idx]
            target=z[packet[:,None],idx]
            for _ in range(4):
                ri=torch.randint(16,(16,),generator=gen)
                old=a[torch.randint(len(a),(16,),generator=gen)]
                for k,mod in nets.items():
                    chosen=mod(sub[ri]) if k=="four" else mod(features[packet[ri]])[torch.arange(16)[:,None],idx[ri]]
                    err=.5*(loss(chosen,target[ri])+loss(mod(features[old]),z[old]))
                    step(mod,opts[k],err)
        if ep in (0,3):
            estimates.append(evaluate())
    return dict(seed=seed,after_48_updates=estimates[0],after_192_updates=estimates[1])


def main():
    torch.set_num_threads(2)
    dev=read(HERE.parent/"20261207_eye_outcome_credit/run/craftax/dev.pt")
    result={}
    latest=read(E.HERE/"run/train/eye_5000.pt")["eye"]
    x,y=latest["anchor"]
    paths=[("u5000",latest),("fixed80",read(HERE/"run/fixed80/final.pt"))]
    for label,state in paths:
        head=H(512); head.load_state_dict(state["candidate"])
        args=(state["mean"],state["std"])
        result[label]={"version":state["version"],
            "dev":diagnose(head,normalized(dev["x"],*args),dev["y"].sum(-1,keepdim=True),
                           [q[0] for q in dev["rows"]],False),
            "dense_train_anchors":diagnose(head,normalized(x,*args),y/state["scale"],np.arange(len(x))//16,True)}
        print(label,json.dumps(result[label]),flush=True)
    save=HERE/"run/eye_pool_context_20261210.json"
    save.write_text(json.dumps(result,indent=2)+"\n")
    result["refits"]=[]
    for seed in (917729,918121,318219):
        out=random_fit(x,y,dev,seed)
        print(seed,json.dumps(out),flush=True)
        result["refits"].append(out)
        save.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
