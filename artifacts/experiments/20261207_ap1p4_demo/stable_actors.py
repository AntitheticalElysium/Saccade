"""Short causal display filtering with an explicit factual error budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

from .deliver import FULL_READER
from .play import load_reader
from .temporal import REFIT, mapped, RUN

OUT=RUN/"reliability"
READER=FULL_READER
SCENES=RUN/"step4000"
EVENTS=REFIT.P.PIXELS


class Filter:
    def __init__(self,phase_override,ghost_ratio,ghost_speed):
        self.phase_override=phase_override
        self.ghost_ratio=ghost_ratio
        self.ghost_speed=ghost_speed
        self.reset()

    def reset(self):
        self.phase=None
        self.pending=None
        self.prior=None
        self.prior_phase=None

    def step(self,phase,confidence,ghosts,hypotheses,ratios):
        accepted=list(ghosts)
        if self.phase is None or phase==self.phase or phase==self.pending or confidence>=self.phase_override:
            self.phase=phase
            self.pending=None
        else:
            self.pending=phase
        if self.prior_phase==phase==self.phase==0 and self.prior is not None:
            for i,(old,current,new,ratio) in enumerate(zip(self.prior,ghosts,hypotheses,ratios,strict=True)):
                if old is None or current is not None or ratio<self.ghost_ratio:
                    continue
                delta=np.asarray(new)-old
                delta[0]=(delta[0]+112)%224-112
                if np.linalg.norm(delta)<=self.ghost_speed:
                    accepted[i]=new
        # Only a raw detection can maintain an eligible track into another frame.
        self.prior=ghosts
        self.prior_phase=phase
        return self.phase,accepted


@torch.inference_mode()
def probabilities(reader,z):
    p=mapped(reader,torch.as_tensor(z).float())
    _,_,status=reader.heads(p)
    confidence,phase=status[:,:6].softmax(-1).max(-1)
    queues=[reader.ghosts(a) for a in p.split(48)]
    logits, offsets=tuple(
        torch.cat([row[i] for row in queues]) for i in (0,1))
    q=logits.softmax(-1)
    best,index=q[...,:81].max(-1)
    confidence_raw,raw_index=q.max(-1)
    absent=(raw_index==81)|(confidence_raw<reader.ghost_thresholds[:4])
    local=offsets.gather(2,index[...,None,None].expand(-1,-1,1,2)).squeeze(2)
    xy=(torch.stack((index%9,index//9),-1)+local)*32
    return (phase.numpy(),confidence.numpy(),xy.masked_fill(absent[...,None],float("nan")).numpy(),
            xy.numpy(),(best/q[...,81].clamp_min(1e-7)).numpy())


def points(frame):
    p=EVENTS.sprites(frame)
    return [[np.nan,np.nan] if p[k] is None else list(p[k][:2]) for k in REFIT.GHOST.NAMES]


@torch.inference_mode()
def factual(reader,encoder,eps,n,seed,exclude=()):
    rng=np.random.default_rng(seed)
    output=[]
    used=0
    for i in rng.permutation(len(eps)):
        ep=eps[i]
        if ep.key in exclude or ep.T<80:
            continue
        phase=REFIT.P.D.episode_fields(ep)["game_state"].numpy()
        cuts=np.flatnonzero(phase[1:]!=phase[:-1])+1
        allowed=cuts[(cuts>32)&(cuts<ep.T-26)&(phase[cuts]!=5)]
        if not len(allowed):
            continue
        pick=int(rng.choice(allowed))
        start=pick-12
        end=pick+16
        imgs=REFIT.P.D.frames_of(ep,start,end)
        z=encoder.periphery(torch.from_numpy(imgs))[0].float()
        output.append((probabilities(reader,z),phase[start:end+1],np.asarray([points(x) for x in imgs]),ep.key))
        used+=1
        if used==n:
            break
    return output


def as_point(z):
    return None if np.all(~np.isfinite(z)) else z.tolist()


def filtered(values,variant):
    f=Filter(**variant)
    ph,ghost=[],[]
    for a,b,c,d,e in zip(*values):
        x,y=f.step(int(a),b,[as_point(k) for k in c],d.tolist(),e)
        ph.append(x)
        ghost.append([[np.nan,np.nan] if g is None else g for g in y])
    return np.asarray(ph),np.asarray(ghost)


def measure(tapes,variant):
    result=dict(frames=0,phase_wrong=0,phase_switch=0,false_nonplay=0,
                true_switches=0,caught_by_one=0,missed_ghosts=0,false_ghosts=0,within8=0,ghost_toggles=0,
                true_ghosts=0)
    for values,phase,truth,_ in tapes:
        pred,ghost=filtered(values,variant) if variant is not None else (values[0],values[2])
        switch=np.flatnonzero(phase[1:]!=phase[:-1])+1
        at=(phase==0)
        visible=np.isfinite(ghost[...,0])
        real=np.isfinite(truth[...,0])
        delta=ghost-truth
        delta[...,0]=(delta[...,0]+112)%224-112
        row=dict(frames=len(phase),phase_wrong=(pred!=phase).sum(),phase_switch=(pred[1:]!=pred[:-1]).sum(),
                 false_nonplay=(at&(pred!=0)).sum(),true_switches=len(switch),
                 caught_by_one=sum((pred[t:min(t+2,len(pred))]==phase[t]).any() for t in switch),
                 missed_ghosts=(real&~visible).sum(),false_ghosts=(~real&visible).sum(),
                 within8=(np.linalg.norm(delta,axis=-1)<=8).sum(),true_ghosts=real.sum(),
                 ghost_toggles=((visible[1:]!=visible[:-1])&real[1:]&real[:-1]&at[1:,None]&at[:-1,None]).sum())
        for k,v in row.items():
            result[k]+=int(v)
    return result


def velocity(tapes):
    spread=[]
    for _,ph,truth,_ in tapes:
        d=truth[1:]-truth[:-1]
        d[...,0]=(d[...,0]+112)%224-112
        vec=np.linalg.norm(d,axis=-1)
        active=(ph[1:]==0)&(ph[:-1]==0)
        spread.extend(vec[active][np.isfinite(vec[active])])
    return float(np.quantile(spread,.99))


@torch.inference_mode()
def saved(reader,eps):
    meta=json.loads((SCENES/"uniform.json").read_text())
    for mode in ("uniform","eye20"):
        data=[]
        for b,row in enumerate(meta["rows"]):
            i,t,n=(row[k] for k in ("index","prefix","frames"))
            ep=eps[i]
            imgs=REFIT.P.D.frames_of(ep,t,t+n-1)
            phase=np.asarray(REFIT.P.D.episode_fields(ep)["game_state"])[t:t+n]
            with np.load(SCENES/f"{mode}-{b}.npz") as trace:
                v=probabilities(reader,trace["periphery"])
            data.append((v,phase,np.array([points(x) for x in imgs]),ep.key))
        yield mode,data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    r=load_reader(READER)
    encoder,cfg=REFIT.frozen_encoder(a.checkpoint)
    eps=REFIT.P.D.load_split(cfg)
    held={x["episode"] for x in json.loads((SCENES/"uniform.json").read_text())["rows"]}
    cal=factual(r,encoder,eps["train"],36,40293)
    dev=factual(r,encoder,eps["dev"],28,40294,held)
    speed=velocity(cal)
    base=measure(cal,None)
    options=[]
    for phase in (.6,.75,.88,2.):
        for cutoff in (.33,.5,.67,.85,2.):
            cfg=dict(phase_override=phase,ghost_ratio=cutoff,ghost_speed=speed)
            vals=measure(cal,cfg)
            if (vals["false_ghosts"]<=base["false_ghosts"]+1 and vals["caught_by_one"]>=base["caught_by_one"]-1
                    and vals["phase_wrong"]<=base["phase_wrong"]+int(.002*base["frames"])):
                options.append((cfg,vals))
    cfg,null=({"phase_override":0.,"ghost_ratio":2.,"ghost_speed":speed},base)
    best=min(options+[(cfg,null)],key=lambda x:
             (x[1]["phase_wrong"],x[1]["phase_switch"],-x[1]["within8"],x[1]["ghost_toggles"]))
    report=dict(selected=best[0],cal={"raw":base,"filtered":best[1]},dev={})
    for mode,tape in [("factual",dev),*saved(r,eps["dev"])]:
        report["dev"][mode]={"raw":measure(tape,None),"filtered":measure(tape,best[0])}
    OUT.mkdir(exist_ok=True)
    (OUT/"reader-stability.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
