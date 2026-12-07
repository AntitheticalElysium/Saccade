"""Evaluate the saved eye heads on identical factual views and common uniform history."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, train as T

from .eye_recheck import GATE, setup
from .temporal import REFIT, RUN


@torch.inference_mode()
def visual_features(world, cfg, eps, roots, future, seed):
    warm = 48
    length = warm + future
    rng = np.random.default_rng(seed)
    fix = D.fixation_prior(rng, (len(roots),length))
    recs = [[(i,i+1,t,*window) for t,window in zip(range(at-warm,at+future),fix[i],strict=True)]
            for i,at in enumerate(roots)]
    data = T.tensors(D.gather(eps,recs), torch.device("cpu"))
    rgb = data["frames"]
    obs = world.perception(rgb, data["fixation"])
    first = data["first"].clone()
    first[:,0] = True
    prior = world.record.zero(len(roots))
    _, raw = world.record.scan(world.record.input(obs.p),first,prior)
    signal = cfg["edm"]["shortcut"]["context_signal"]
    tau = signal / world.denoiser.k_max
    g = torch.Generator().manual_seed(seed + 10)
    z0, z1 = (torch.randn(x.shape, generator=g) for x in (obs.p,obs.v))
    pc, vc = (1-tau)*z0+tau*obs.p,(1-tau)*z1+tau*obs.v
    ri, _ = world.record.scan(world.record.input(obs.p+cfg["record"]["denoiser_noise"]*(z0-obs.p)),first,prior)
    emb = world.belief.percept_embed(obs, raw)
    tokens = world.belief.tokens(emb, *(data[k] for k in ("reward","terminated","action")))
    y, _ = world.belief(tokens, world.belief.initial(len(roots)))
    predicted = torch.cat((torch.zeros_like(y[:, :1]),y[:,1::2]),1)[:,warm:length]
    den = world.denoiser
    span = lambda q: q[:,warm:].flatten(0,1).unsqueeze(1)
    code = torch.full_like(span(data["prev_action"]), M.shortcut_code(signal,den.k_max.bit_length()-1,den.k_max))
    x = GR.physical_base(den,span(pc),span(vc),span(ri),code,span(data["prev_action"]))
    sq = torch.arange(M.N)
    angle = torch.cat(((sq%M.GRID)[:,None]*den.f_space,(sq//M.GRID)[:,None]*den.f_space),-1)
    angle = torch.cat((angle,torch.zeros(1+den.K,angle.shape[-1])),0)[None,None,None]
    v = GR.current_tokens(den,x,world.belief.memory(predicted.flatten(0,1).unsqueeze(1)),
                         (angle.cos(),angle.sin()))
    return GR.take_windows(v,C.WIN).unflatten(0,(len(roots),future)),rgb[:,warm:].numpy()


def masks(frames):
    answer = {k: [] for k in ("Pac-Man","a named ghost","score")}
    for f in frames:
        s = REFIT.P.PIXELS.sprites(f)
        entries = {"Pac-Man":[s["pacman"]],"a named ghost":[s[k] for k in REFIT.GHOST.NAMES],"score":[(60,12)]}
        for k, actors in entries.items():
            cells = [int(a[1]//32)*9+int(a[0]//32) for a in actors if a is not None]
            tape=C.WIN.numpy()
            answer[k].append((np.isin(tape,cells).any(1),bool(cells)))
    return {k:(np.stack([a for a,_ in v]),np.asarray([b for _,b in v])) for k,v in answer.items()}


def readings(probs, valid):
    result = {}
    avg = probs.mean(0)
    for k,(mask, there) in valid.items():
        weighted = (probs*mask).sum(1)
        independent = (avg*mask).sum(1)
        result[k] = dict(samples=int(there.sum()), uniform=float(mask[there].mean()),
                         head=float(weighted[there].mean()), changes_with_scene=float((weighted-independent)[there].mean()))
    result["top_window"] = [int(avg.argmax()//7+1),int(avg.argmax()%7+1),float(avg.max())]
    result["entropy_nats"] = float(-(probs*np.log(np.maximum(probs,1e-12))).sum(1).mean())
    return result


def storyboard(frames, live, candidate, dest):
    fig, axes = plt.subplots(2,4,figsize=(10.4,6.8),layout="constrained")
    for t,ax in zip((0,2,4,6,8,10,12,14),axes.flat,strict=True):
        ax.imshow(frames[t,:,32:256])
        for probs,c in ((live,"#1fff88"),(candidate,"#68c4ff")):
            r,x = C.CENTRES[int(probs[t].argmax())].tolist()
            ax.add_patch(Rectangle((32*(x-1)-32,32*(r-1)),96,96, fill=False,linewidth=2,edgecolor=c))
        ax.set_title(f"Frame {t+1}",fontsize=9)
        ax.set_axis_off()
    fig.suptitle("Preferred 3×3 crop on one real DEV sequence",fontsize=16)
    fig.legend(handles=[Line2D([],[],color="#1bbf72",lw=2,label="Published head"),
                        Line2D([],[],color="#339be0",lw=2,label="Candidate at 3,500")],
               loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(dest,dpi=130)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    w,cfg=GATE.V4.load(a.checkpoint,torch.device("cpu"))
    split=D.load_split(cfg)["dev"]
    eps, at = [], []
    rng=np.random.default_rng(314191)
    for i in rng.permutation(len(split)):
        ep=split[i]
        f=D.episode_fields(ep)["game_state"].numpy()
        windows=np.convolve((f==0).astype(int),np.ones(16,dtype=int),"valid")
        pool=np.flatnonzero(windows==16)
        pool=pool[(pool>=48)&(pool+16<=ep.T)]
        if len(pool):
            eps.append(ep)
            at.append(int(rng.choice(pool)))
        if len(eps)==24: break
    states={}
    for version in (29,30,31,32):
        cp=a.checkpoint.with_name(f"ckpt_{version}.pt")
        state=torch.load(cp,map_location="cpu",mmap=True,weights_only=False)["fixation_controller"]
        label=f"candidate_{state['version']}"
        states[label]=setup(state,w,"candidate")
        if version==32:
            states["published"]=setup(state,w,"published")
    recordings={k:[] for k in states}
    images=[]
    for j in range(0,len(eps),2):
        f,rgb=visual_features(w,cfg,eps[j:j+2],at[j:j+2],16,7860+j)
        for name,head in states.items():
            scores=GR.probabilities(*[head[0],f.flatten(0,1),*head[1:]],torch.ones(())).reshape(len(rgb),16,49)
            recordings[name].append(scores.cpu().numpy())
        images.append(rgb)
    images=np.concatenate(images)
    recordings={k:np.concatenate(v) for k,v in recordings.items()}
    valid=masks(images.reshape(-1,*images.shape[2:]))
    result={k:readings(v.reshape(-1,49),valid) for k,v in recordings.items()}
    for v in result.values():
        for role, r in v.items():
            if isinstance(r,dict):
                r["mixture20"]=.8*r["uniform"]+.2*r["head"]
    folder=RUN/"eye3500"
    (folder/"scene-gaze.json").write_text(json.dumps(dict(games=len(eps),frames=len(eps)*16,heads=result),indent=2)+"\n")
    storyboard(images[0],recordings["published"][0],recordings["candidate_876"][0],folder/"scene-gaze.png")


if __name__=="__main__":
    main()
