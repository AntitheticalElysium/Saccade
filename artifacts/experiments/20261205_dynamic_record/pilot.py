"""Short matched continuation through the actual AP1 training loss and state carry."""
import copy
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
G=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.grafts")
F=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.record_fit")
D,M,R,TR,DEV=G.D,G.M,G.R,G.TR,G.DEV
OUT=Path(__file__).resolve().parent/"run"
STEPS=48
N=4


def fit(cfg,ck,mode,updates):
    torch.manual_seed(122379)
    cfg=copy.deepcopy(cfg)
    steps=STEPS
    rate=.15
    if mode in ("older","older_clean","coupled"):
        width=cfg["denoiser"]["temporal_window"]
        depth=cfg["denoiser"]["layers"]//cfg["denoiser"]["temporal_every"]
        cfg["data"]["context_prefix"]=width*(depth+1)
        cfg["record"]["denoiser_older_only"]=mode=="older"
        cfg["record"]["denoiser_latest_context"]=mode=="coupled"
        steps=64
        rate=.3
    if mode in ("feedback","paired"):
        cfg["record"]["feedback_training"]=dict(teacher_signal=4,probability=.5,paired_teacher=mode=="paired")
    eps=D.load_split(cfg)["train"]
    prefix=cfg["data"]["context_prefix"]
    streams=D.Streams(eps,N,prefix,seed=122380,targets_offsets=D.frame_offsets(eps))
    model=M.M0(cfg).to(DEV)
    model.load_state_dict(ck["model"])
    model.denoiser.checkpoint=True
    params=model.param_groups()
    o=cfg["optimizer"]
    opt=torch.optim.AdamW(params,lr=o["lr"],betas=tuple(o["betas"]),eps=o["eps"])
    opt.load_state_dict(ck["opt"])
    for group in opt.param_groups:
        group["lr"]=rate*o["lr"]*group["lr_scale"]
    cache=torch.zeros((N,prefix+1,cfg["belief"]["width"]),device=DEV)
    carry=model.belief.initial(N,DEV)
    record=model.record.zero(N,DEV)
    with (OUT/f"{mode}.jsonl").open("w") as log:
        for u in range(updates):
            chunk=streams.next(steps)
            opt.zero_grad(set_to_none=True)
            ms=[]
            for rows in (np.arange(2),np.arange(2,4)):
                boot=np.random.default_rng(122381+u).random(N)<cfg["edm"]["shortcut"]["self_fraction"]
                sub=D.select(chunk,rows)
                out=TR.p1_losses(model,sub,M.carry_rows(carry,rows),cache[rows],None,cfg,boot[rows],
                                  ck["state"]["update"]+u,record=record[rows])
                terms,c,c0,r=out
                ((model.harmoniser(TR.groups(terms))+terms["noise"])/2).backward()
                M.carry_put(carry,rows,c)
                cache[rows]=c0
                record[rows]=r
                ms.append(float(terms["g1"].detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),o["grad_clip"],error_if_nonfinite=True)
            opt.step()
            log.write(json.dumps(dict(update=u+1,g1=float(np.mean(ms))))+"\n")
            log.flush()
            if (u+1)%16==0 or u==0:
                print(mode,u+1,round(float(np.mean(ms)),6),flush=True)
    torch.save(model.state_dict(),OUT/f"{mode}.pt")


@torch.no_grad()
def evaluate(cfg,ck,mode="feedback",final=None):
    if final is None:
        eps,sites,position=F.heldout(cfg)
    else:
        check=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.context_confirm")
        eps,groups=check.panels(cfg)
        wanted=groups[final]
        sites=[(e,t) for e,t,_ in wanted]
        position=np.asarray([p for _,_,p in wanted])
    tracker=R.Tracker().to(DEV).eval()
    tracker.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    models={}
    names=("native",) if mode=="medoid" else ("native","clean",mode)
    for name in names:
        model=M.M0(cfg).to(DEV).eval()
        weights=ck["model"] if name=="native" else torch.load(OUT/f"{name}.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(weights)
        models[name]=model
    if mode in ("paired","medoid"):
        models["medoid"]=models["native"]
    errors={name:[] for name in models}
    floor={name:[] for name in models}
    for i in range(0,len(sites),6):
        local=sites[i:i+6]
        n=len(local)
        for name,model in models.items():
            rng=np.random.default_rng(122390+i)
            fix=D.fixation_prior(rng,(n,G.STEPS))
            warm=[]
            for e,t in local:
                _,w=R.game_pass(model,cfg,eps,e,rng,[t])
                warm.append((*w[t],int(D.episode_fields(eps[e])["actions_taken"][t-1])))
            chunk=D.gather(eps,[[(e,j+1,t+k,*fix[j,k]) for k in range(G.STEPS)] for j,(e,t) in enumerate(local)])
            data=TR.tensors(chunk,DEV)
            with TR.autocast(DEV,cfg):
                factual=model.perception(data["frames"],data["fixation"])
            real=tracker.read(factual.p.flatten(0,1).float())[0].reshape(n,G.STEPS,2).cpu().numpy()
            floor[name].append(R.gap(real,position[i:i+n]))
            arm="medoid" if name=="medoid" else "native"
            pred,_=G.do_roll(model,cfg,warm,factual,data,data["fixation"],arm,122391+i,tracker)
            errors[name].append(R.gap(pred,position[i:i+n]))
        print("evaluate",i+n,len(sites),flush=True)
    errors={k:np.concatenate(v) for k,v in errors.items()}
    boot=np.random.default_rng(122392).integers(len(sites),size=(4096,len(sites)))
    hit={name:z<=8 for name,z in errors.items()}
    result={}
    for name,z in hit.items():
        contrasts={}
        for control in ("native","clean") if "clean" in hit else ("native",):
            d=z.astype(float)-hit[control]
            contrasts[control]=dict(mean=d.mean(0).tolist(),interval=np.quantile(d[boot].mean(1),[.025,.975],axis=0).T.tolist())
        observed=np.concatenate(floor[name])
        result[name]=dict(hit=z.mean(0).tolist(),contrasts=contrasts,
                          factual_hit=float((observed<=8).mean()),factual_median_px=float(np.nanmedian(observed)))
    suffix=f"_{final}_{mode}" if final else ("" if mode=="feedback" else f"_{mode}")
    np.savez(OUT/f"rollout_rows{suffix}.npz",**errors,sites=np.array(sites))
    (OUT/f"results{suffix}.json").write_text(json.dumps(result,indent=2)+"\n")
    print({n:(z["hit"][-1],z["contrasts"]["native"]["interval"][-1]) for n,z in result.items()},flush=True)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    ck=torch.load(R.W.CKPT,map_location="cpu",weights_only=False)
    cfg=ck["cfg"]
    if ARGS and ARGS[0]!="evaluate":
        fit(cfg,ck,ARGS[0],int(ARGS[1]))
    else:
        evaluate(cfg,ck,ARGS[1] if len(ARGS)>1 else "feedback",ARGS[2] if len(ARGS)>2 else None)


if __name__=="__main__":
    main()
