"""Matched world rollouts and viewer metrics for the demo proposal sampler."""
import argparse
import importlib
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .motion_rank import DEMO, RUN
from .proposals import PLAY, Session

LONG=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.long_probe")
TRACK=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.player_track")
MODES={"baseline":(0,0.,.96),"native_split":(1,0.,.96),"coherent":(4,0.,.96),
       "steer":(4,.75,.96),"steer2":(2,.75,.96),"steer_wide":(4,1.5,.90),"guarded":(4,.75,.96)}
MODES["joint"]=(4,.75,.96)
MODES["mixed"]=(4,.95,.96)
MODES["dual"]=(4,.75,.96)
MODES["expanded"]=(8,.75,.96)
MODES["constrained"]=(8,.75,.96)
MARGINS={"guarded":.30}
LIFECYCLE={"joint":.85}
GUIDANCE={"mixed":.75}
DUAL={"dual","expanded","constrained"}


def xyz(r):
    return [p if p is not None else (np.nan,np.nan) for p in [r["pac"],*r["ghosts"]]]


@torch.inference_mode()
def scores(reader,supplement,z,hidden,truth,actual):
    reads=[]
    for p in torch.as_tensor(z).split(24):
        reads.extend(reader.read(p))
    proposals=TRACK.actor_choices(reader,z,supplement,hidden)
    tracker=TRACK.ActorTracks()
    state=[]
    for r,h,opts in zip(reads,hidden,proposals,strict=True):
        item=supplement.step(r,torch.as_tensor(h))
        state.append(tracker.step(item,lambda:opts))
    shown=np.asarray([xyz(r) for r in state]); raw=np.asarray([xyz(r) for r in reads])
    phase=np.array([r["phase"] for r in reads]); valid=(actual==0)
    present=np.isfinite(shown[...,0]); expected=np.isfinite(truth[...,0]); present_raw=np.isfinite(raw[...,0])
    close=TRACK.distance(shown,truth)<=8
    delta=TRACK.distance(shown[1:,0],shown[:-1,0]); common=(phase[1:]==0)&(phase[:-1]==0)
    moving=(delta>1.5)&(delta<=12)&common
    return dict(frames=len(z),real_active=int(valid.sum()),active_when_expected=int(((phase==0)&valid).sum()),
                pac_visible=int((present[:,0]&valid).sum()),pac_expected=int((expected[:,0]&valid).sum()),
                tracked_ghosts=int((present[:,1:]&valid[:,None]).sum()),ghost_expected=int((expected[:,1:]&valid[:,None]).sum()),
                missing=(expected&~present&valid[:,None]).sum(0).tolist(),
                raw_missing=(expected&~present_raw&valid[:,None]).sum(0).tolist(),
                within8=(close&valid[:,None]).sum(0).tolist(),
                false=(~expected&present&valid[:,None]).sum(0).tolist(),
                ghost_gap=LONG.gap(present[:,1:],expected[:,1:]&valid[:,None]),
                pac_gap=LONG.gap(present[:,0:1],expected[:,0:1]&valid[:,None]),
                moving=int(moving.sum()),path=float(delta[moving].sum()),
                jump=int(((delta>16)&common).sum()), predicted_phase=np.bincount(phase,minlength=6).tolist())


def cases(eps, test, n):
    if test=="pilot":
        yield from [(name,i,p,s,n) for name,i,p,s in LONG.make_cases(eps) if name in ("live","fresh_80","midgame_38")]
        return
    used={i for _,i,_,_ in LONG.make_cases(eps)}
    rng=np.random.default_rng(912154)
    k=0
    for i in rng.permutation(len(eps)):
        e=eps[i]; f=D.episode_fields(e)
        if i in used or f.get("stratum")!="complete" or e.T<n+100:
            continue
        ph=f["game_state"].numpy()
        starts=np.flatnonzero((ph[:-1]==1)&(ph[1:]==0))+1
        if not len(starts) or starts[0]+n+1>=e.T or int(f["level"][0])!=1:
            continue
        t=int(starts[0])
        yield f"episode_{i}",int(i),t+1,int(rng.integers(1,100000000)),n
        k+=1
        if k==3:
            return
    raise RuntimeError("Not enough held-out games of the requested length")


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes",nargs="+",choices=MODES)
    parser.add_argument("--group",choices=("pilot","long"),default="pilot")
    parser.add_argument("--frames",type=int,default=96)
    parser.add_argument("--roots",type=int,default=3)
    parser.add_argument("--label",default="")
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    model,cfg=DEMO.AUDIT.V4.load(DEMO.STOP,torch.device(args.device))
    eps=D.load_split(cfg)["dev"]
    reader=PLAY.load_reader(DEMO.FULL_READER)
    sup=PLAY.Supplement(reader,DEMO.OUT/"hidden-reader-480.pt")
    out={}
    roots=list(cases(eps,args.group,args.frames))[:args.roots]
    label=(args.group+"_"+args.label) if args.label else args.group
    dest=RUN/(label+"-"+"-".join(args.modes)+".json")
    for mode in args.modes:
        count,control,rho=MODES[mode]
        out[mode]=[]
        for name,i,p,seed,n in roots:
            e=eps[i]; f=D.episode_fields(e)
            keys=f["actions_taken"][p-1:p+n-1].numpy()
            settings=SimpleNamespace(episode=i,prefix=p,seed=seed,stable_sampling=True,capture_evidence=True)
            world=Session(model,cfg,eps,settings,reader,count,control,rho,MARGINS.get(mode,0.),LIFECYCLE.get(mode,0.),
                          branch_guidance=GUIDANCE.get(mode,0.),dual=mode in DUAL,
                          preserve_player=mode=="constrained") if count else PLAY.Acquisition(model,cfg,eps,settings,None)
            zs,hs,fixes,times,rewards,picks=[],[],[],[],[],[]
            for key in keys:
                obs,fix,dt=world.advance(int(key))
                zs.append(obs.periphery.numpy()); hs.append(obs.physical.half().numpy()); fixes.append(fix)
                times.append(dt); rewards.append(obs.reward); picks.append(world.proposals.pick if count else 0)
                if obs.terminal:
                    break
            z,h=np.asarray(zs),np.asarray(hs)
            actual=np.asarray(f["game_state"][p:p+len(z)])
            rgb=D.frames_of(e,p,p+len(z)-1)
            truth=np.array([[actor if actor is not None else (np.nan,np.nan) for actor in DEMO.REFIT.P.pixels(img)[:5]] for img in rgb])
            result=scores(reader,sup,z,h,truth,actual)
            result.update(case=name, episode=e.key, index=i, prefix=p, seed=seed, end=world.terminal,
                          reward=float(sum(rewards)), p50_ms=float(np.median(times[2:])*1000),
                          p95_ms=float(np.quantile(times[2:],.95)*1000), selected=np.bincount(picks,minlength=max(1,count)).tolist())
            out[mode].append(result)
            traces=RUN/f"{label}-{mode}-{name}.npz"
            np.savez(traces,initial=world.initial_tokens.numpy(),periphery=z,physical=h,fixation=fixes,
                     keys=keys[:len(z)],rewards=rewards)
            dest.write_text(json.dumps(out,indent=2)+"\n")
            print(mode,result,flush=True)


if __name__=="__main__":
    main()
