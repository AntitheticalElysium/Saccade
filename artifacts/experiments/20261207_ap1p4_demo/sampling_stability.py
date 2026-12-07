"""Compare causal sampling changes on the same stopped world and input tapes."""
import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M

from .deliver import BUNDLE, FULL_READER
from .play import load_reader, opening_episode
from .temporal import REFIT, RUN

AUDIT=importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.replay")
OUT=RUN/"reliability"
STOP=AUDIT.STEM/"regraded/ckpt_33.pt"
PRESETS={"native":(0.,1,1.),"noise80":(.80,1,1.),"noise96":(.96,1,1.),
         "gaze4":(0.,4,1.),"action125":(0.,1,1.25)}


class SampleHook:
    """Correlate only the two initial physical noise draws. Native context and fine draws remain untouched."""

    def __init__(self,rho=0.,guidance_scale=1.):
        self.rho=rho
        self.guidance_scale=guidance_scale
        self.previous=[None,None]

    def run(self,sample,den,shapes,action,memory,fix,cache,cfg,gen=None,**kw):
        draw=torch.randn
        original_step=den.step
        seen=0
        physical=0

        def initial(*args,**kwargs):
            nonlocal seen
            value=draw(*args,**kwargs)
            if kwargs.get("generator") is gen and seen<2:
                pos=seen
                seen+=1
                before=self.previous[pos]
                if before is not None:
                    value=(self.rho*before+(1.-self.rho**2)**.5*value)
                self.previous[pos]=value
            return value

        def step(x,code,a,mem,look,prior,keep=None,place=None):
            nonlocal physical
            actual,updates=original_step(x,code,a,mem,look,prior,keep,place)
            # Guidance is limited to the first two coarse steps. The late rendering stays native.
            if isinstance(code,tuple):
                return actual,updates
            physical+=1
            if self.guidance_scale==1. or physical>2:
                return actual,updates
            null,_=original_step(x,code,torch.full_like(a,-1),mem,look,prior,place=place)
            return (actual[0]+(self.guidance_scale-1.)*(actual[0]-null[0]),*actual[1:]),updates

        with patch.object(torch,"randn",initial),patch.object(den,"step",step):
            return sample(den,shapes,action,memory,fix,cache,cfg,gen,**kw)


class Session(AUDIT.V4.Session):
    def __init__(self,model,cfg,episodes,index,prefix,seed,preset):
        super().__init__(model,cfg,episodes,index,prefix,seed)
        rho,self.dwell,scale=PRESETS[preset]
        self.hook=SampleHook(rho,scale)
        self.last=None

    def step(self,command):
        native=M.sample
        uniform=D.fixation_prior

        def gaze(rng,shape):
            new=uniform(rng,shape)
            if self.last is None or self.tick%self.dwell==0:
                self.last=new
            return self.last

        def sample(den,*args,**kw):
            return self.hook.run(native,den,*args,**kw)

        with patch.object(D,"fixation_prior",gaze),patch.object(M,"sample",sample):
            return super().step(command)


def specs(episodes):
    result=[]
    for k,r in enumerate(AUDIT.starts()):
        if k not in (0,1,3,6):
            continue
        i=next(i for i,e in enumerate(episodes) if e.key==r["episode"])
        result.append((f"tape_{k}",i,r["prefix"],r["seed"],r["factual"]["frames"]))
    i,p=opening_episode(episodes)
    result.append(("opening",i,p,1205,40))
    return result


def validation_specs(episodes):
    excluded={r["episode"] for r in AUDIT.starts()}
    i,_=opening_episode(episodes)
    excluded.add(episodes[i].key)
    rng=np.random.default_rng(2026120705)
    cases=[]
    for group in ("fresh","midgame"):
        for i in rng.permutation(len(episodes)):
            e=episodes[i]
            f=D.episode_fields(e)
            if e.key in excluded or f.get("stratum")!="complete" or e.T<130:
                continue
            phase=np.asarray(f["game_state"])
            if group=="fresh":
                candidates=np.flatnonzero((phase[:-1]==1)&(phase[1:]==0))+1
                if not len(candidates) or int(f["level"][0])!=1:
                    continue
                t=int(candidates[0])
                if np.any(np.asarray(f["rewards"][:t])):
                    continue
            else:
                valid=np.convolve((phase==0).astype(int),np.ones(40,dtype=int),"valid")==40
                candidates=np.flatnonzero(valid)
                candidates=candidates[(candidates>=96)&(candidates<=500)]
                if not len(candidates):
                    continue
                t=int(rng.choice(candidates))
            cases.append((f"{group}_{i}",int(i),t+1,int(rng.integers(1,1<<27)),40))
            excluded.add(e.key)
            if sum(x[0].startswith(group) for x in cases)==8:
                break
    assert len(cases)==16
    return cases


def turns(reader,initial,z):
    world=reader.read(initial[None])[0]["pac"]
    samples=[r[0] for r in REFIT.P.decode(reader,z)]
    converted=[None if v is None else [float(q) for q in v] for v in samples]
    return dict(initial=world,positions=converted)


@torch.inference_mode()
def run(presets,group,device):
    OUT.mkdir(exist_ok=True)
    model,cfg=AUDIT.V4.load(STOP,torch.device(device))
    episodes=D.load_split(cfg)["dev"]
    reader=load_reader(FULL_READER)
    all_specs=validation_specs(episodes) if group=="validation" else specs(episodes)
    output={}
    for name in presets:
        output[name]={}
        if group=="open":
            todo=[all_specs[-1]]
        else:
            todo=all_specs
        for title,i,p,seed,n in todo:
            fields=D.episode_fields(episodes[i])
            recorded=fields["actions_taken"][p-1:p+n-1].numpy()
            beams={"recorded":recorded}
            if title=="opening" or title.startswith("fresh"):
                beams.update(left=np.full(9,2),right=np.full(9,4),release=np.zeros(9,dtype=int))
            for branch,keys in beams.items():
                session=Session(model,cfg,episodes,i,p,seed,name)
                zs,rs=[],[]
                for key in keys:
                    obs=session.step(int(key))
                    zs.append(obs.periphery)
                    rs.append(obs.reward)
                    if obs.terminal:
                        break
                z=torch.stack(zs)
                decoded=REFIT.P.decode(reader,z)
                entry=dict(episode=episodes[i].key,frames=len(z),ended=session.terminal,
                           **turns(reader,session.initial_tokens,z))
                if branch=="recorded":
                    images=D.frames_of(episodes[i],p,p+len(z)-1)
                    phase=fields["game_state"][p:p+len(z)].numpy()
                    truth=[REFIT.P.pixels(rgb) for rgb in images]
                    entry["score"]=REFIT.P.stats(truth,decoded,phase==0)
                    a=np.asarray([[x is not None for x in row[1:5]] for row in truth])
                    b=np.asarray([[x is not None for x in row[1:5]] for row in decoded])
                    entry["flicker_while_factual_ghost_stays"] = int(((b[:-1]!=b[1:])&a[:-1]&a[1:]).sum())
                    entry["shown_when_factual_ghost_absent"] = int((b & ~a & (phase==0)[:,None]).sum())
                    np.savez(OUT/f"{name}-{title}.npz",initial=session.initial_tokens.numpy(),
                             periphery=z.numpy(),rewards=np.asarray(rs),keys=keys[:len(z)])
                output[name][title+"_"+branch]=entry
            print(name,title,output[name][title+"_recorded"].get("score",{}),flush=True)
        (OUT/f"sampling-{group}.json").write_text(json.dumps(output,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--presets",nargs="+",choices=PRESETS,default=list(PRESETS))
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--group",choices=("all","open","validation"),default="all")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.presets,a.group,a.device)


if __name__=="__main__":
    main()
