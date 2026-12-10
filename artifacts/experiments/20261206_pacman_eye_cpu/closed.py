"""Compare the looks each eye acquires on the same recorded trajectory."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import chooser as C, model as M, data as D, train as T
from artifacts.pacman_display.world import load_world

from .fit_and_read import ci, labels, load
from .measure import CONSERVATIVE, NATIVE, PAST, RUN, features, load_head, prepare, probs, reward_matrix, visuals


def draw(p, uniforms):
    return torch.searchsorted(p.double().cumsum(-1),uniforms[...,None].contiguous()).squeeze(-1).clamp_max(48)


@torch.inference_mode()
def acquired_anchor(model,cfg,start,head,uniform,warm,future,learned_fraction=.8):
    den=model.denoiser
    t=PAST
    tau=cfg["edm"]["shortcut"]["context_signal"]/den.k_max
    idx=cfg["edm"]["shortcut"]["context_signal"]
    n=len(uniform)
    code=torch.full((n,1),M.shortcut_code(idx,den.k_max.bit_length()-1,den.k_max))
    obs,data=start["obs"],start["data"]
    ri,rs=start["ri"],start["rs"]
    cache,carry,bp=deepcopy(start["cache"]),start["carry"],start["belief"]
    noisy=start["history"]
    noise_g=noisy[1]-tau*obs.g
    looks=[]
    for t in range(PAST,PAST+warm+1):
        s=slice(t,t+1)
        p,v=noisy[0][:,s],noisy[2][:,s]
        pa=data["prev_action"][:,s]
        mem=model.belief.memory(bp),ri[:,s]
        if isinstance(head,torch.Tensor):
            dist=head.expand(n,-1)
            if t == PAST+warm:
                x=features(den,p,v,ri[:,s],code,pa,mem[0])
        elif head is None and t != PAST+warm:
            dist=torch.full((n,49),1/49)
        else:
            x=features(den,p,v,ri[:,s],code,pa,mem[0])
            dist=torch.full((n,49),1/49) if head is None else probs(head,x,learned_fraction)
        pick=draw(dist,uniform[:,t-PAST])
        looks.append(pick)
        if t==PAST+warm:
            break
        f=C.CENTRES[pick,None]
        g=model.perception.sharp(M.crop(data["frames"][:,t],f[:,0]))[:,None]
        inp=(p,noise_g[:,s]+tau*g,v)
        _,kv=den.step(inp,code,pa,mem,f,cache)
        cache=den.commit(cache,kv)
        latent=model.belief.percept_embed(M.Percept(obs.p[:,s],g,obs.v[:,s],f),rs[:,s])
        tk=model.belief.tokens(latent,*(data[k][:,s] for k in ("reward","terminated","action")))
        y,carry=model.belief(tk,carry)
        bp=y[:,1:2]
    branch=dict(obs=obs,data=data,ri=ri,rs=rs,t=torch.full((n,),t),inputs=(p,noise_g[:,s],v),mem=mem,
                cache=cache,carry=carry,future=future)
    return branch,x,dist,pick,torch.stack(looks,1)


@torch.inference_mode()
def run_policy(model,cfg,start,head,uniform,warm,probe,future,seed,alternative=None,learned_fraction=.8):
    branch,x,dist,pick,looks=acquired_anchor(model,cfg,start,head,uniform,warm,future,learned_fraction)
    reward=reward_matrix(model,branch,torch.arange(49).expand(len(uniform),-1))
    exact=(dist[...,None]*reward).sum(1)
    observed=visuals(model,cfg,branch,pick[:,None],probe,seed)[:,0,:]
    if alternative is None or alternative is head:
        alternate = exact
    else:
        candidate=probs(alternative,x,learned_fraction)
        alternate = (candidate[...,None]*reward).sum(1)
    return exact,observed,dist,looks,reward.mean(1),alternate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--batch",type=int,default=3)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--checkpoint",type=Path,default=NATIVE)
    p.add_argument("--head",type=Path,default=RUN/"local_refit.pt")
    p.add_argument("--transfer",action="store_true",help="Also replay the conservative Craftax head as a diagnostic")
    p.add_argument("--cross",action="store_true",help="Separate replay-history and final-lookup effects")
    p.add_argument("--learned-fraction",type=float,default=.8)
    p.add_argument("--name",default="own_history")
    a=p.parse_args()
    if not 0 <= a.learned_fraction <= 1:
        p.error("--learned-fraction must lie in [0, 1]")
    torch.set_num_threads(a.threads)
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    assert not model.record.fovea, "Current CPU acquisition assumes a coarse-only spatial record"
    probe=load("dev")
    eps={x.key:x for x in D.load_split(cfg)["dev"]}
    sites=[row for row in probe["position"] if row[1]>=PAST+a.warm][:a.count]
    if len(sites)<a.count:
        p.error("Not enough held-out sites with the requested factual history")
    heads={"uniform":None,"native_refit":load_head(a.head)}
    meta=torch.load(a.head,map_location="cpu",weights_only=True)
    assert meta["world_sha256"]==T.file_sha256(a.checkpoint),"Refit the eye to the checkpoint being scored"
    if a.transfer:
        heads["craftax_transfer"]=load_head(CONSERVATIVE)
    logs={k:[] for k in heads}
    rng=np.random.default_rng(120641)
    clock=perf_counter()
    for i in range(0,len(sites),a.batch):
        rows=sites[i:i+a.batch]
        start=prepare(model,cfg,[(eps[k],t-a.warm,z) for k,t,z in rows],120642+i,extra=a.warm)
        uniforms=torch.tensor(rng.random((len(rows),a.warm+1)))
        target=torch.as_tensor(rng.integers(49,size=len(rows)))
        t=PAST+a.warm+1
        future=(start["history"][0][:,t:t+1],torch.randn(start["obs"].g[:,t:t+1].shape,generator=torch.Generator().manual_seed(120643+i)),
                start["history"][2][:,t:t+1])
        for name,head in heads.items():
            logs[name].append(run_policy(model,cfg,start,head,uniforms,a.warm,target,future,120644+i,
                                         heads["native_refit"] if a.cross else None,a.learned_fraction))
        if i==0 or (i//a.batch)%4==0 or i+a.batch>=len(sites):
            print("own history",i+len(rows),"/",len(sites),"s",round(perf_counter()-clock,1),flush=True)
    merged={k:tuple(torch.cat(v) for v in zip(*items)) for k,items in logs.items()}
    ref=merged["uniform"]
    categories={"all":np.ones(len(sites),bool),"ordinary":np.array([v=="ordinary" for _,_,v in sites]),
                "uncommon_reward":np.array([v=="uncommon_reward" for _,_,v in sites]),
                "terminal":np.array([v=="terminal" for _,_,v in sites])}
    occ,phase=labels(sites)
    stats={"sites":len(sites),"gaze_choices_before_anchor":a.warm,"learned_fraction":a.learned_fraction,
           "seconds":perf_counter()-clock,"arms":{}}
    for name,(y,observed,p,looks,_,_) in merged.items():
        d=torch.cat((y-ref[0],(observed-ref[1])[:,1:]),-1).numpy()
        stats["arms"][name]={"groups":{key:{metric:ci(d[mask,j]) for j,metric in
                                           enumerate(("exact_final_reward","exact_final_continuation","sampled_final_visual"))}
                                         for key,mask in categories.items()},
                             "coverage":{k:{"visible":int(valid.sum()),"hit":float((p.numpy()*m).sum(1)[valid].mean())}
                                         for k,(m,valid) in occ.items() if valid.any()},
                             "look_histogram":torch.bincount(looks.flatten(),minlength=49).reshape(7,7).tolist()}
    if a.cross:
        native=merged["native_refit"]
        splits={"learned_final_on_uniform_history":ref[5]-ref[4], "learned_final_on_learned_history":native[0]-native[4],
                "earlier_acquisition_under_uniform_last_look":native[4]-ref[4]}
        stats["decomposition"]={k:{metric:ci(v[:,i].numpy()) for i,metric in enumerate(("reward","continuation"))} for k,v in splits.items()}
        torch.testing.assert_close(native[0]-ref[4],splits["learned_final_on_learned_history"]+splits["earlier_acquisition_under_uniform_last_look"],atol=1e-7,rtol=1e-6)
    RUN.joinpath(a.name+".json").write_text(json.dumps(stats,indent=2)+"\n")
    np.savez(RUN.joinpath(a.name+".npz"),sites=np.asarray(sites),phase=phase,
             **{k+"_looks":v[3].numpy() for k,v in merged.items()})
    print(json.dumps({k:v["groups"]["all"] for k,v in stats["arms"].items()},indent=2),flush=True)


if __name__=="__main__":
    main()
