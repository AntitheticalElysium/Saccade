"""Targeted real-target fine-tune on the measured closed record path."""
import copy
import json

import numpy as np
import torch

from .record_fit import DEV,D,H,M,OUT,R,TR,do_roll,heldout
from .record_predict import collect


def train(model,cfg,bank,corrupt,whole=False):
    den=copy.deepcopy(model.denoiser).eval().requires_grad_(False)
    if whole:
        den.requires_grad_(True)
    else:
        den.record_read.requires_grad_(True)
        den.blocks[0].requires_grad_(True)
    params=[p for p in den.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01)
    rng=torch.Generator().manual_seed(121793)
    gent=torch.Generator(device=DEV).manual_seed(121794)
    meters=[]
    for i in range(240):
        idx=torch.randint(len(bank[2]),(12,),generator=rng)
        select=lambda t:t[idx].to(DEV)
        truth=tuple(select(z) for z in bank[0])
        rec=select(bank[1][int(corrupt and i%2==0)])
        bp,pa,fix=(select(z) for z in bank[2:5])
        h=[select(z) for z in bank[-1]]
        cache=dict(t=den.window,kv=[tuple(h[j:j+2]) for j in range(0,len(h),2)])
        levels=torch.randint(den.k_max,(2,*pa.shape),device=DEV,generator=gent)
        ti=tuple(k.float()/den.k_max for k in levels)
        codes=tuple(M.shortcut_code(k,den.k_max.bit_length()-1,den.k_max) for k in levels)
        slopes=(ti[0],ti[1],ti[0])
        def diffuse(z,scale):
            factor=scale.reshape(*scale.shape,*([1]*(z.ndim-scale.ndim)))
            return z*factor+(1-factor)*torch.randn(z.shape,device=DEV,generator=gent)
        inp=tuple(diffuse(x,t) for x,t in zip(truth,slopes))
        with TR.autocast(DEV,cfg):
            y=den.step(inp,codes,pa,(bp,rec),fix,cache)[0]
            s,b=cfg["edm"]["shortcut"]["ramp"]
            loss=sum(((a.float()-b0.float()).square().flatten(2).sum(-1)*(s*t+b)).mean()
                     for a,b0,t in zip(y,truth,slopes))/sum(x[0,0].numel() for x in truth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step()
        if (i+1)%80==0:
            meters.append(float(loss.detach()))
            print("fit",corrupt,i+1,meters[-1],flush=True)
    return den.requires_grad_(False),meters


@torch.no_grad()
def test(model,cfg,variants,stem="record_exposure",arms=None):
    eps,sites,positions=heldout(cfg)
    ref=R.Tracker().to(DEV).eval()
    ref.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    results={k:[] for k in variants}
    for j in range(0,len(sites),6):
        n=min(6,len(sites)-j)
        batch=sites[j:j+n]
        rng=np.random.default_rng(121690+j)
        looks=D.fixation_prior(rng,(n,H))
        warm=[]
        model.denoiser=variants["native"]
        for e,s in batch:
            _,w=R.game_pass(model,cfg,eps,e,rng,[s])
            warm.append((*w[s],int(D.episode_fields(eps[e])["actions_taken"][s-1])))
        c=TR.tensors(D.gather(eps,[[(e,q+1,s+t,*looks[q,t]) for t in range(H)] for q,(e,s) in enumerate(batch)]),DEV)
        with TR.autocast(DEV,cfg):
            factual=model.perception(c["frames"],c["fixation"])
        for name,net in variants.items():
            model.denoiser=net
            arm="native" if arms is None else arms.get(name,"native")
            y,_=do_roll(model,cfg,warm,factual,c,c["fixation"],arm,121691+j,ref)
            results[name].append(R.gap(y,positions[j:j+n]))
        print(j+n,len(sites),flush=True)
    results={a:np.concatenate(x) for a,x in results.items()}
    np.savez(OUT/f"{stem}_rows.npz",**results,sites=np.asarray(sites))
    rnd=np.random.default_rng(121692).integers(len(sites),size=(4096,len(sites)))
    out={}
    for k,z in results.items():
        h=z<=8
        delta=h.astype(float)-(results["native"]<=8)
        out[k]=dict(hits=h.mean(0).tolist(),delta=delta.mean(0).tolist(),
                    interval=np.quantile(delta[rnd].mean(1),[.025,.975],axis=0).T.tolist())
    return out


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    model.requires_grad_(False)
    native=model.denoiser
    bank=collect(model,cfg,feedback=True)
    clean,c=train(model,cfg,bank,False)
    robust,r=train(model,cfg,bank,True)
    out=test(model,cfg,{"native":native,"clean_control":clean,"robust":robust})
    (OUT/"record_exposure.json").write_text(json.dumps(dict(world=R.W.WORLD,corpus=cfg["data"]["corpus"],
                                                           clean=c,corrupt=r,report=out),indent=2)+"\n")
    print({k:[q["hits"][0],q["hits"][4],q["hits"][9]] for k,q in out.items()},flush=True)
    torch.save({k:v for k,v in robust.state_dict().items() if k.startswith(("record_read.","blocks.0."))},
               OUT/"record_exposure.pt")


if __name__=="__main__":
    main()
