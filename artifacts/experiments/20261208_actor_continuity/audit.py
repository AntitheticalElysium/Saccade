"""Trace the same decoded observations through alternative causal display paths."""
import argparse
import json
from collections import Counter
from importlib import import_module
import numpy as np
import torch
from saccade import data as D
from .tapes import PLAY, TRACK, OUT, SUP, READER, CKPT, PRESENT

LIFE = import_module("artifacts.experiments.20261207_demo_lifecycle.presentation")
ID = import_module("artifacts.experiments.20261207_demo_identity_eye.identity")


def coords(row):
    return np.asarray([p if p is not None else (np.nan,np.nan) for p in [row["pac"],*row["ghosts"]]],float)


def measure(x, phase, scared, reference=None, active=None):
    playing = (phase==0)
    valid = np.repeat(playing[:,None],5,axis=1)
    valid[scared,1:] = False
    seen = np.isfinite(x[...,0])
    steps = TRACK.distance(x[:-1], x[1:])
    same = valid[:-1] & valid[1:]
    both = seen[:-1] & seen[1:] & same
    # Keep jumps at frightened or phase glitches in a separate, less selective count.
    consecutive = playing[1:,None] & playing[:-1,None]
    counts = dict(opportunities=valid, missing=~seen&valid, switches=(seen[:-1]!=seen[1:])&same,
                  jumps=(steps>16)&consecutive, moving=(steps>1.5)&(steps<=16)&both,
                  returns=np.zeros_like(valid), long_returns=np.zeros_like(valid), large=np.zeros_like(valid))
    for actor in range(5):
        ids=np.flatnonzero(seen[:,actor]&playing)
        if len(ids)<2:
            continue
        i,j=ids[:-1],ids[1:]
        distance=TRACK.distance(x[i,actor],x[j,actor])
        span=j-i
        # A reappearance counts even if the reader briefly dropped out of play.
        counts["returns"][j[(span>1)&(span<=7)&(distance>16)],actor]=True
        counts["long_returns"][j[(span>7)&(distance>16)],actor]=True
        counts["large"][j[(span<=7)&(distance>32)],actor]=True
    if reference is not None:
        truth=np.isfinite(reference[...,0])
        counts.update(real=truth&active[:,None],correct=(TRACK.distance(reference,x)<=8)&active[:,None],
                      false=~truth&seen&active[:,None], absent=truth&~seen&active[:,None])
    return {k:[int(v[:,0].sum()),int(v[:,1:].sum())] for k,v in counts.items()}


def attribute(x,observations,phase,scared,raw_phase,status):
    seen=np.isfinite(x[...,0])
    result=[Counter(),Counter()]
    for i in range(1,len(x)):
        if phase[i]!=0:
            continue
        for k in range(5):
            group=result[int(k>0)]
            if not seen[i,k]:
                if k and scared[i]:
                    continue
                peaks=[float(o.probability.max()) for o in observations[i][k]]
                group["absent"]+=1
                if max(peaks)<.06:
                    group["no_peak"]+=1
                if seen[i-1,k] and any(o.select(x[i-1,k],14,.04)[0] is not None for o in observations[i][k]):
                    group["missed_local"]+=1
                continue
            if not seen[i-1,k] or phase[i-1]!=0 or TRACK.distance(x[i-1,k],x[i,k])<=16:
                continue
            group["jumps"]+=1
            group["raw_phase_bypass"]+=int(raw_phase[i]!=0 or raw_phase[i-1]!=0)
            group["fright_bypass"]+=int(k>0 and (scared[i] or scared[i-1]))
            group["track_"+status[i][k]]+=1
            for label,point in (("near",x[i-1,k]),("destination",x[i,k])):
                hits=sum(o.select(point,14,.06)[0] is not None for o in observations[i][k])
                group[label+str(hits)]+=1
    return result


@torch.inference_mode()
def prepare(reader,sup,p,h,ended):
    raw=[r for piece in p.split(32) for r in reader.read(piece)]
    evidence=TRACK.actor_choices(reader,p)
    if h is not None:
        evidence[1:]=TRACK.actor_choices(reader,p[1:],sup,h)
    combined=[sup.step(r,h[t-1] if t and h is not None else None) for t,r in enumerate(raw)]
    return raw,combined,evidence,h,ended


def trace(data,reader,mode):
    raw,combined,evidence,h,ended=data
    tracks=TRACK.ActorTracks()
    life=LIFE.Lifecycle(True,SUP/"phase-reader.pt",reader)
    identity=ID.IdentityGuard(cautious=True)
    if mode in ("updated","supported"):
        final=PLAY.DisplayContinuity(check_absence=mode=="supported")
    elif mode!="baseline":
        final=import_module("artifacts.experiments.20261208_actor_continuity.steady").Continuity(mode)
    shown=[]; status=[]
    for t,r in enumerate(combined):
        options=lambda:evidence[t]
        if mode.startswith("motion") or mode in ("updated","supported"):
            r=final.phase_evidence(r)
        row=r if mode.startswith("single") or mode=="motion_joint" else tracks.step(r,options)
        status.append([z.status for z in tracks.tracks])
        row=life.update(row,h[t-1] if t and h is not None else None,ended and t==len(raw)-1)
        if mode!="single_free":
            row=identity.apply(row,options)
        if mode=="motion_only":
            final.previous=row["phase"]
        elif mode!="baseline":
            row=final.step(row,options)
        shown.append(row)
    x=np.asarray(list(map(coords,shown)))
    phase=np.array([r["phase"] for r in shown])
    scared=np.array([bool(r["frightened"]) for r in shown])
    return x,phase,scared,status


def main():
    parse=argparse.ArgumentParser()
    parse.add_argument("ids",nargs="+",type=int)
    parse.add_argument("--modes",nargs="+",default=["baseline"])
    parse.add_argument("--tag",default="initial")
    parse.add_argument("--factual",action="store_true")
    args=parse.parse_args()
    torch.set_num_threads(2)
    reader=PLAY.load_reader(READER)
    sup=PLAY.Supplement(reader,SUP/"hidden-reader.pt")
    checkpoint=torch.load(CKPT,map_location="cpu",weights_only=False,mmap=True)
    eps=D.load_split(checkpoint["cfg"])["dev"]
    if args.factual:
        encoder=PLAY.REFIT.frozen_encoder(CKPT)[0]
    results={}
    for k in args.ids:
        tape=np.load(OUT/f"tape{k}.npz")
        assert str(tape["digest"])==reader.world_sha256
        p=torch.tensor(np.concatenate([tape["initial"][None].reshape(1,81,16),tape["p"]]))
        h=torch.tensor(tape["h"])
        ep=eps[int(tape["index"])]
        t=int(tape["prefix"])
        ref=None; active=None
        if ep.T>=t+len(p)-2:
            frames=D.frames_of(ep,t-1,t+len(p)-2)
            ref=np.asarray([[p if p is not None else (np.nan,np.nan) for p in PRESENT.pixels(f)] for f in frames])
            active=D.episode_fields(ep)["game_state"][t-1:t+len(p)-1].numpy()==0
        if args.factual:
            with torch.inference_mode():
                p=torch.cat([encoder.periphery(x)[0].cpu() for x in torch.from_numpy(frames).split(24)])
                h=None
        data=prepare(reader,sup,p,h,bool(tape["terminal"]) and not args.factual)
        result={"frames":len(p)-1}
        save={}
        for mode in args.modes:
            x,phase,scared,status=trace(data,reader,mode)
            rawphase=np.array([r["phase"] for r in data[0]])
            result[mode]=measure(x,phase,scared,ref,active)
            if args.factual:
                true_phase=D.episode_fields(ep)["game_state"][t-1:t+len(p)-1].numpy()
                actual=np.flatnonzero((true_phase[1:]==2)&(true_phase[:-1]==0))+1
                starts=np.flatnonzero((phase[1:]==2)&(phase[:-1]==0))+1
                result[mode]["death"]=[len(actual),sum(bool(np.any(abs(starts-i)<=2)) for i in actual),
                                       sum(bool(np.all(abs(actual-i)>2)) for i in starts)]
                result[mode]["phase_correct"]=int((true_phase==phase).sum())
                save["truth"]=ref
                save["true_phase"]=true_phase
            if mode=="baseline":
                result["attribution"]=attribute(x,data[2],phase,scared,rawphase,status)
                result["raw"]=measure(np.array(list(map(coords,data[0]))),phase,scared,ref,active)
                save.update(raw=np.asarray(list(map(coords,data[0]))),phase=phase,scared=scared,rawphase=rawphase)
            save[mode+"_phase"]=phase
            save[mode+"_scared"]=scared
            save[mode]=x
        np.savez(OUT/f"{args.tag}-{k}.npz",**save)
        results[k]=result
        print(k,json.dumps(result),flush=True)
        (OUT/f"{args.tag}.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
