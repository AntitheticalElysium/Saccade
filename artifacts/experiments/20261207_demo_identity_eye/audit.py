"""Count Pac-Man jumps onto Blinky on the actual paced, lifecycle-filtered demo tapes."""
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from .identity import IdentityGuard, TRACK

LIFE=importlib.import_module("artifacts.experiments.20261207_demo_lifecycle.presentation")
OLD=importlib.import_module("artifacts.experiments.20261207_demo_lifecycle.probe")
STUDY=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.study")
RUN=Path(__file__).resolve().parent/"run"


def audit(rows, truth):
    last,last_frame,last_phase=None,-1,0
    counts=Counter(); cases=[]
    for i,r in enumerate(rows):
        p=r["pac"]; red=r["ghosts"][0]; q=truth[i]
        counts["visible"]+=p is not None
        counts["correct8"]+=p is not None and q is not None and TRACK.distance(p,q)<=8
        if p is None:
            continue
        if last is not None and r["phase"]==0:
            d=float(TRACK.distance(last,p))
            if d>16:
                counts["jumps"]+=1
                if red is not None and TRACK.distance(red,p)<=10 and TRACK.distance(last,red)>18:
                    counts["red_jumps"]+=1
                    kind="after_gap" if i-last_frame>1 else "after_phase" if last_phase!=0 else "active"
                    counts[kind]+=1
                    cases.append(dict(frame=i,previous=last,player=p,red=red,speed=d,gap=i-last_frame,kind=kind))
        last,last_phase,last_frame=p,r["phase"],i
    return dict(counts),cases


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    reader=STUDY.PLAY.load_reader(STUDY.DEMO.FULL_READER)
    sup=STUDY.PLAY.Supplement(reader,STUDY.DEMO.OUT/"hidden-reader-480.pt")
    cfg=torch.load(STUDY.DEMO.STOP,map_location="cpu",mmap=True,weights_only=False)["cfg"]
    eps=D.load_split(cfg)["dev"]
    result={}
    files=("long_actor_priority-constrained.json","long_qualification-constrained.json")
    for fn in files:
        file=STUDY.RUN/fn; group=file.stem.split("-")[0]
        result[group]={}
        for item in json.loads(file.read_text())["constrained"]:
            with np.load(STUDY.RUN/f"{group}-constrained-{item['case']}.npz") as tape:
                z=tape["periphery"]; h=tape["physical"]
            e=eps[item["index"]]; t=item["prefix"]
            truth=[STUDY.DEMO.REFIT.P.pixels(f)[0] for f in D.frames_of(e,t,t+len(z)-1)]
            batch=[row for q in torch.from_numpy(z).float().split(24) for row in reader.read(q)]
            evidence=TRACK.actor_choices(reader,z,sup,h)
            tracker=TRACK.ActorTracks()
            life=LIFE.Lifecycle(supplement=True)
            guards={"identity":IdentityGuard(),"cautious":IdentityGuard(cautious=True)}
            after={k:[] for k in guards}; raw=[]; overrides={k:Counter() for k in guards}
            for i,(r,feature,full) in enumerate(zip(batch,h,evidence,strict=True)):
                state=sup.step(r,torch.from_numpy(feature))
                state=tracker.step(state,lambda:full)
                state=life.update(state,torch.from_numpy(feature),item["end"] and i==len(z)-1)
                raw.append(state)
                for name,guard in guards.items():
                    after[name].append(guard.apply(state,lambda:full))
                    overrides[name][guard.status]+=1
            result[group][item["case"]]={k:audit(v,truth) for k,v in {"current":raw,**after}.items()}
            result[group][item["case"]]["overrides"]={k:dict(v) for k,v in overrides.items()}
    (RUN/"red-jumps.json").write_text(json.dumps(result,indent=2,default=lambda scalar:scalar.item())+"\n")
    for group,rows in result.items():
        for name,v in rows.items():
            print(group,name,*(v[k][0] for k in ("current","identity","cautious")),v["overrides"],flush=True)


if __name__=="__main__":
    run()
