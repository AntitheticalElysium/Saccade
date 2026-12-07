"""Bounded same-history test of how much the last look can change game-over forecasts."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, train as T

from .eye_recheck import GATE, setup
from .temporal import RUN

MEAS = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.measure")
WARM = 48


@torch.inference_mode()
def factual(model, cfg, split, roots, seed):
    n = len(roots)
    eps = [split[i] for i, _ in roots]
    look = D.fixation_prior(np.random.default_rng(seed), (n, WARM+2))
    data = D.gather(eps, [[(j,j+1,t,*f) for t,f in zip(range(at-WARM-1,at+1),look[j],strict=True)]
                          for j,(_,at) in enumerate(roots)])
    data = T.tensors(data,torch.device("cpu"))
    rgb = data["frames"]
    x = model.perception(rgb,data["fixation"])
    first = data["first"].clone()
    first[:,0]=True
    zero = model.record.zero(n)
    _, clean = model.record.scan(model.record.input(x.p),first,zero)
    seedgen=torch.Generator().manual_seed(seed+1)
    noise=torch.randn(x.p.shape,generator=seedgen)
    lnoise=torch.randn(x.v.shape,generator=seedgen)
    sc = cfg["edm"]["shortcut"]
    tau = sc["context_signal"]/model.denoiser.k_max
    p,v = tau*x.p + (1-tau)*noise, tau*x.v + (1-tau)*lnoise
    reads, _ = model.record.scan(model.record.input(x.p+cfg["record"]["denoiser_noise"]*(noise-x.p)),first,zero)
    base = M.Percept(x.p[:,:WARM],x.g[:,:WARM],x.v[:,:WARM],x.fix[:,:WARM])
    emb=model.belief.percept_embed(base,clean[:,:WARM])
    tok=model.belief.tokens(emb,*(data[k][:,:WARM] for k in ("reward","terminated","action")))
    y,carry=model.belief(tok,model.belief.initial(n))
    at=torch.full((n,),WARM,dtype=torch.long)
    code=torch.full((n,1),M.shortcut_code(sc["context_signal"],model.denoiser.k_max.bit_length()-1,model.denoiser.k_max))
    step=slice(WARM,WARM+1)
    feat=MEAS.features(model.denoiser,p[:,step],v[:,step],reads[:,step],code,data["prev_action"][:,step],
                       model.belief.memory(y[:,-1:]))
    return dict(obs=x,data=data,t=at,rs=clean,carry=carry),feat


def interval(x):
    x=np.asarray(x)
    draws=np.random.default_rng(8139).integers(len(x),size=(6000,len(x)))
    span=np.quantile(x[draws].mean(1),[.025,.975])
    return [float(x.mean()),*span.tolist()]


@torch.inference_mode()
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint",type=Path)
    args=a.parse_args()
    torch.set_num_threads(2)
    model,cfg=GATE.V4.load(args.checkpoint,torch.device("cpu"))
    state=torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=False)["fixation_controller"]
    heads={k:setup(state,model,k) for k in ("published","candidate")}
    dev=D.load_split(cfg)["dev"]
    roots,_=GATE.terminal_sites(dev,24,np.random.default_rng(62125))
    result={}
    for label,shift in (("game_over",0),("four_frames_early",-4)):
        summaries=[]
        for j in range(0,len(roots),4):
            sites=[(i,t+shift) for i,t in roots[j:j+4]]
            state_,feat=factual(model,cfg,dev,sites,8300405+j)
            assert bool(state_["data"]["terminated"][:,-1].all()) if not shift else not bool(state_["data"]["terminated"][:,-1].any())
            z=MEAS.reward_matrix(model,state_,torch.arange(49).expand(len(sites),49)).cpu()
            reward,y=z[:,:,0],z[:,:,1]
            choices={k: GR.probabilities(h[0],feat,*h[1:],1.) for k,h in heads.items()}
            for i,(episode,t) in enumerate(sites):
                mean=y[i].mean()
                idx=reward[i].argmax()
                action=dict(game=dev[episode].key,frame=t,
                       uniform=float(mean),
                       best_window_gain=float(y[i].max()-mean),
                       worst_window_gain=float(y[i].min()-mean),
                       reward_best_gain=float(y[i,idx]-mean),
                       reward_range=float(reward[i].max()-reward[i].min()))
                for name,prob in choices.items():
                    action[name]=float((prob[i]*y[i]).sum()-mean)
                summaries.append(action)
        measures={k:interval([d[k] for d in summaries]) for k in
                  ("best_window_gain","worst_window_gain","reward_best_gain","published","candidate","reward_range")}
        result[label]=dict(rows=summaries,summary=measures)
        print(label,measures,flush=True)
    output=RUN/"eye3500"/"terminal-last-look.json"
    output.write_text(json.dumps(dict(games=len(roots),warmup=WARM,world_sha256=T.file_sha256(args.checkpoint),
                                     evaluation=result),indent=2)+"\n")


if __name__=="__main__":
    main()
