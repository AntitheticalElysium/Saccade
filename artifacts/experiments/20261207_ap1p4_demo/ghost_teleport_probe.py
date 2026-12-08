"""Audit physically discontinuous close encounters and visible ghost identity exchanges."""
from collections import Counter
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

from .actor_bridge import ActorBridge
from .actor_evidence import Supplement
from .hidden_evidence import labels
from .long_probe import make_cases
from .play import load_reader
from .player_track import ActorTracks, actor_choices, distance
from .sampling_stability import FULL_READER, OUT, REFIT, STOP

NAMES=("red","pink","cyan","orange")


def display_xy(read):
    return [v if v is not None else (np.nan,np.nan) for v in [read["pac"],*read["ghosts"]]]


def score(reads, truth, active):
    p=np.array([display_xy(r) for r in reads])
    have=np.isfinite(p[...,0])
    exists=np.isfinite(truth[...,0])
    prior,nxt=p[:-1],p[1:]
    movement=distance(prior,nxt)
    ad=active[:-1]&active[1:]
    now_close=distance(p[:,[0]],p[:,1:])<=10
    prior_sep=distance(prior[:,[0]],prior[:,1:])
    jump=(now_close[1:] & (movement[:,1:]>16) & (prior_sep>18) & ad[:,None])
    player_jumps=(movement[:,0]>16)
    match=distance(p,truth)<=8
    real_contact=(distance(truth[:,[0]],truth[:,1:])<=10)&active[:,None]
    swaps=0
    for i,j in combinations(range(1,5),2):
        exchanged=(distance(prior[:,i],nxt[:,j])<14)&(distance(prior[:,j],nxt[:,i])<14)
        distinct=(distance(prior[:,i],prior[:,j])>20)&(distance(nxt[:,i],nxt[:,j])>20)
        swaps+=int((exchanged&distinct&ad&(movement[:,i]>16)&(movement[:,j]>16)).sum())
    # The same player position may be emitted by two separate color heads.
    duplicate=(distance(p[:,[0]],p[:,1:])<3)&active[:,None]
    valid = np.isfinite(movement[:,1:]) & ad[:,None]
    late_jumps=np.zeros_like(jump)
    for k in range(1,5):
        last=None
        for t in range(len(p)):
            if not active[t]:
                last=None
            elif have[t,k]:
                if last is not None and 1<t-last<=5:
                    late_jumps[t-1,k-1]=now_close[t,k-1] and distance(p[last,k],p[t,k])>14+8*(t-last-1)
                last=t
    return dict(jumps=((movement[:,1:]>16)&ad[:,None]).sum(0).tolist(), comparable=valid.sum(0).tolist(),
                pac_jumps=int(((movement[:,0]>16)&ad).sum()), pac_large=int(((movement[:,0]>32)&ad).sum()),
                leap_to_player=jump.sum(0).tolist(), ghost_only_leap=(jump&~player_jumps[:,None]).sum(0).tolist(),
                late_reappear_close=late_jumps.sum(0).tolist(), swaps=swaps, duplicate_pac=duplicate.sum(0).tolist(),
                miss=(exists&~have).sum(0).tolist(), false=(~exists&have).sum(0).tolist(), within8=match.sum(0).tolist(),
                factual_contacts=int(real_contact.sum()),
                supported_contacts=int((real_contact&now_close&match[:,[0]]&match[:,1:]).sum())), jump


def reel(reader,sup,p,physical,actual,phase,warm=False):
    rows=[]
    for part in torch.from_numpy(p).float().split(24):
        rows.extend(reader.read(part))
    evidence=actor_choices(reader,p,sup,physical)
    bridge=ActorBridge(1)
    actors={"gate":ActorTracks(swap=False),"tracks":ActorTracks(),"confirm3":ActorTracks(confirm=3)}
    arms={name:[] for name in ("raw","current",*actors)}
    provenance=[]
    for i,(r,x) in enumerate(zip(rows,evidence,strict=True)):
        use=physical is not None and (i>0 or not warm)
        read=sup.step(r,torch.from_numpy(physical[i])) if use else r
        prev=bridge.step(read)
        arms["raw"].append(r)
        arms["current"].append(prev)
        provenance.append(["raw" if a is not None else "hidden" if b is not None else "bridge" if c is not None else "none"
                           for a,b,c in zip(r["ghosts"],read["ghosts"],prev["ghosts"],strict=True)])
        for name,track in actors.items():
            arms[name].append(track.step(read,lambda:x))
    active=phase==0 if physical is None and not warm else np.array([r["phase"]==0 for r in rows])
    report, sources = {}, Counter()
    for name,v in arms.items():
        report[name],idx=score(v,actual,active)
        if name in actors:
            report[name]["swaps_reassigned"]=actors[name].swaps
        if name=="current":
            for t,i in zip(*np.nonzero(idx),strict=True):
                sources[f"{NAMES[i]}:{provenance[t][i]}→{provenance[t+1][i]}"]+=1
                candidates=evidence[t+1][i+1]
                prior=v[t]["ghosts"][i]
                spot=v[t+1]["ghosts"][i]
                if any(a.select(prior,14,.06)[0] is not None for a in candidates):
                    sources["nearby_alternative"]+=1
                if len(candidates)==2:
                    cell=candidates[1].probability.argmax()
                    if candidates[1].probability[cell]>=.08 and distance(candidates[1].xy[cell],spot)<=12:
                        sources["hidden_agrees"]+=1
    return report,sources


def combine(rows):
    return {k:{m:np.array([r[k][m] for r in rows]).sum(0).tolist() for m in v} for k,v in rows[0].items()}


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement",type=Path,default=OUT/"hidden-reader.pt")
    parser.add_argument("--report",type=Path,default=OUT/"ghost-teleports.json")
    args=parser.parse_args()
    torch.set_num_threads(3)
    enc,cfg=REFIT.frozen_encoder(STOP)
    eps=D.load_split(cfg)["dev"]
    reader=load_reader(FULL_READER)
    sup=Supplement(reader,args.supplement)
    result={}
    for mode in ("stable","focused","burst","eye20"):
        scores, sources=[],Counter()
        for name,i,p,_ in make_cases(eps):
            with np.load(OUT/f"long-{mode}-{name}.npz") as tape:
                z=np.concatenate((tape["initial"][None],tape["periphery"]))
                h=tape["physical"] if "physical" in tape.files else None
            if h is not None:
                h=np.concatenate((np.zeros_like(h[:1]),h))
            e=eps[i]
            f=D.episode_fields(e)
            truth=labels(D.frames_of(e,p-1,p+len(z)-2)).numpy()
            q,s=reel(reader,sup,z,h,truth,f["game_state"][p-1:p+len(z)-1].numpy(),warm=True)
            scores.append(q); sources.update(s)
        result[mode]=combine(scores)
        result[mode]["origin"]=dict(sources)
        print(mode, result[mode], flush=True)
    real=[]
    rng=np.random.default_rng(869723)
    for i in rng.permutation(len(eps)):
        e=eps[i]
        f=D.episode_fields(e)
        phase=f["game_state"].numpy()
        cuts=np.flatnonzero((phase[:-1]==0)&(phase[1:]==2))+1
        cuts=cuts[(cuts>=30)&(cuts+24<e.T)]
        if not len(cuts):
            continue
        t=int(rng.choice(cuts)); p=t-30; end=t+23
        rgb=D.frames_of(e,p,end)
        z=enc.periphery(torch.from_numpy(rgb))[0].float().numpy()
        q,_=reel(reader,sup,z,None,labels(rgb).numpy(),phase[p:end+1])
        real.append(q)
        if len(real)==40:
            break
    result["real_contact_windows"]=combine(real)
    result["real_contact_count"]=len(real)
    args.report.write_text(json.dumps(result,indent=2)+"\n")
    print("contact",result["real_contact_windows"],flush=True)


if __name__=="__main__":
    main()
