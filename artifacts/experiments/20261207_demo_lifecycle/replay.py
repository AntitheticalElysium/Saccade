"""Measure lifecycle presentation on equal decoded dreams and factual death sequences."""
import importlib
import json

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.state import Scene

from .presentation import Lifecycle
from .probe import DEMO, P, S, RUN

LAST=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.motion_rank")


@torch.inference_mode()
def displays(reader, tokens, features=None, terminal=False):
    controls={"old":None,"stable":Lifecycle(),"latent":Lifecycle(supplement=True)}
    views={k:Scene(1,0) for k in controls}
    result={k:[] for k in controls}
    stack=torch.as_tensor(tokens).float()
    h=torch.as_tensor(features) if features is not None else None
    reads=[r for part in stack.split(24) for r in reader.read(part)]
    for i,raw in enumerate(reads):
        for k,choice in controls.items():
            view=raw if choice is None else choice.update(raw,None if h is None else h[i],terminal and i==len(reads)-1)
            result[k].append(views[k].step(view))
    return result


def stats(states):
    phase=np.asarray([r["phase"] for r in states]); lives=np.asarray([r["lives"] for r in states])
    starts=(phase[:-1]!=2)&(phase[1:]==2)
    alive=np.r_[True,phase[:-1]!=2]
    ended=np.r_[phase[1:]!=2,True]
    on=np.flatnonzero((phase==2)&alive); off=np.flatnonzero((phase==2)&ended)
    one_frame=(phase[:-2]==2)&(phase[2:]==2)&(phase[1:-1]!=2)
    t=np.array([r["t"] for r in states])
    pac=[r["pac"] for r in states]
    moving=sum(a is not None and b is not None and a!=b for a,b,p,q in zip(pac[:-1],pac[1:],phase[:-1],phase[1:],strict=True) if p==q==2)
    return dict(starts=int(starts.sum()),single_frame_interruptions=int(one_frame.sum()),
                max_death=max((int(b-a+1) for a,b in zip(on,off,strict=True)),default=0),
                finishes_animation=int(((phase==2)&(t>=195)&(t<201)).sum()),death_pixels_moved=moving,
                ready_after_death=int(((phase[:-1]==2)&(phase[1:]==1)).sum()),last=int(phase[-1]),
                lost_lives=int((lives[1:]<lives[:-1]).sum()),gained_lives=int((lives[1:]>lives[:-1]).sum()))


def latency(states, target, phase):
    hits=np.flatnonzero(np.array([r["phase"] for r in states[target:target+9]])==phase)
    return int(hits[0]) if len(hits) else None


def factual(reader,enc,episodes,count):
    rng=np.random.default_rng(522007)
    selected=[]
    for i in rng.permutation(len(episodes)):
        e=episodes[i]; f=D.episode_fields(e)
        phase=np.asarray(f["game_state"])
        starts=np.flatnonzero((phase[:-1]==0)&(phase[1:]==2))+1
        for t in rng.permutation(starts):
            follow=np.flatnonzero((phase[t:-1]==2)&(phase[t+1:]==1))
            if not len(follow) or not 0<follow[0]<58:
                continue
            ready=t+int(follow[0])+1
            a,b=int(t)-16,ready+13
            if a<0 or b>=e.T or any(phase[t:ready]!=2):
                continue
            selected.append((int(i),a,int(t),ready,b)); break
        if len(selected)>=count:
            break
    out={k:dict(die2=0,die8=0,ready2=0,ready8=0,false_death=0,lives_ready_by3=0,death_pose_motion=0) for k in ("old","stable","latent")}
    actual_lengths=[]
    for i,a,t,ready,b in selected:
        e=episodes[i]; f=D.episode_fields(e)
        rgb=D.frames_of(e,a,b)
        tokens=enc.periphery(torch.as_tensor(rgb))[0].float()
        actual_lengths.append(ready-t)
        for key,states in displays(reader,tokens).items():
            died,spawn=latency(states,t-a,2),latency(states,ready-a,1)
            m=out[key]
            m["die2"]+=int(died is not None and died<=2); m["die8"]+=int(died is not None)
            m["ready2"]+=int(spawn is not None and spawn<=2); m["ready8"]+=int(spawn is not None)
            m["false_death"]+=sum(r["phase"]==2 for r in states[:t-a])
            m["lives_ready_by3"]+=int(states[ready-a+3]["lives"]==int(f["lives"][ready+3]))
            m["death_pose_motion"]+=stats(states)["death_pixels_moved"]
    return dict(count=len(selected),median_nominal_duration=float(np.median(actual_lengths)),stats=out)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    reader=P.PLAY.load_reader(DEMO.FULL_READER)
    model,cfg=DEMO.REFIT.frozen_encoder(DEMO.STOP)
    episodes=D.load_split(cfg)["dev"]
    data=LAST.RUN
    result={}
    for record in ("long_stress-baseline-steer-expanded.json","long_actor_priority-constrained.json","long_qualification-constrained.json"):
        file=data/record
        group=file.stem.split("-")[0]
        result[group]={}
        for mode,arms in json.loads(file.read_text()).items():
            result[group][mode]={}
            for item in arms:
                with np.load(data/f"{group}-{mode}-{item['case']}.npz") as sample:
                    w=displays(reader,sample["periphery"],sample["physical"],item["end"])
                    result[group][mode][item["case"]]={k:stats(v) for k,v in w.items()}
        print(group,result[group],flush=True)
    result["factual"]=factual(reader,model,episodes,40)
    print("factual",result["factual"],flush=True)
    (RUN/"presentation-audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
