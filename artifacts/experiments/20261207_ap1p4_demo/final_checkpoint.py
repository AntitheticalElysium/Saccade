"""Read-only evaluation of the stopped AP1-P4 checkpoint on the archived panels."""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import ghost_read

from .checkpoint_audit import READERS, REPLAY, REF_RUN, RUN, STEERING
from .play import load_reader

P4 = STEERING.P4
ARM = P4.PANEL
GHOST = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.ghost_guard")
HELD = importlib.import_module("artifacts.experiments.20261206_steering_decision.held_motion")
STEP = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.one_step")
EVENTS = importlib.import_module("artifacts.experiments.20261207_pacman_v4_review.events")
REWARDS = importlib.import_module("artifacts.experiments.20261207_pacman_v4_review.reward_events")
EXP = RUN.parent.parent
V2 = {"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}


class Tracker:
    def __init__(self,reader):
        self.reader=reader

    def read(self,tokens):
        r=self.reader
        p=tokens.float()
        if hasattr(r,"matrix"):
            p=p@r.matrix + r.bias
        xy, prob = r.player.read(p)
        return xy.masked_fill((prob<r.player_threshold)[...,None],float("nan")), prob


def uncertainty(d,seed=3007):
    ix=np.random.default_rng(seed).integers(len(d),size=(12000,len(d)))
    return [float(np.mean(d)), *np.quantile(d[ix].mean(1), [.025,.975]).tolist()]


@torch.inference_mode()
def steer(model,cfg,reader):
    path=ARM.HERE/"run"
    panel=json.loads((path/"sealed_v4_dev.json").read_text())
    ARM.SHORT.warm_short=P4.warm_short
    eps=D.load_split(cfg)["dev"]
    use=SimpleNamespace(player=Tracker(reader))
    draws,xy=ARM.evaluate(panel,model,cfg,eps,use)
    both=P4.both(panel,xy)
    results=dict(roots=len(panel["trials"]),both=both.sum(1).tolist(),draws=draws,
                 factual=ARM.factual_floor(panel,model,eps,use)["both_first_directions_correct"])
    files={"v4_prime":P4.HERE/"run/judge/v4_dev_tracks.npz","v2":path/"v2_dev_tracks.npz"}
    for name,f in files.items():
        with np.load(f) as saved:
            was=P4.both(panel,dict(saved))
        results["versus_"+name]={"reference":was.sum(1).tolist(),
                                 "delta":uncertainty((both.astype(float)-was).mean(0))}
    return results,xy


@torch.inference_mode()
def held(model,cfg,reader):
    h=HELD
    grouped={}
    for a in json.loads((h.ROOT/"held_panel.json").read_text()):
        grouped.setdefault(a["key"],a)
    rows=list(grouped.values())
    ledger={(a["key"],a["frame"]):a["values"] for a in
            map(json.loads,(h.ROOT/"captured_engine.jsonl").read_text().splitlines())}
    command=[max(a["options"],key=lambda x:x[1])[0] for a in rows]
    states=[ledger[r["key"],r["frame"]] for r in rows]
    orig=np.array([v[opt]["anchor"][:2] for v,opt in zip(states,command,strict=True)])
    goal={"reversal":h.S.delta(np.array([v[k]["states"][0][:2] for v,k in zip(states,command,strict=True)]),orig),
          "release":h.S.delta(np.array([v["0"]["states"][0][:2] for v in states]),orig)}
    with np.load(h.POS) as f:
        offsets=dict(zip(f["keys"],np.r_[0,np.cumsum(f["lengths"])]))
        prior=f["pos"][[offsets[r["key"]]+r["frame"]-2 for r in rows]]
    motion=h.S.delta(orig,prior)
    use=((h.S.norm(motion)>1.5)&(h.S.norm(goal["reversal"])>1.5)&(h.S.aim(motion,goal["reversal"])<-.7))
    eps=D.load_split(V2)["final"]
    tracker=Tracker(reader)
    draws={k: [] for k in goal}
    for i in range(0,len(rows),8):
        g=rows[i:i+8]
        assert all(eps[r["index"]].key==r["key"] for r in g)
        warm=[P4.warm_short(model,cfg,eps,r["index"],r["frame"],48) for r in g]
        for k in goal:
            cmd=list(map(int,command[i:i+len(g)])) if k=="reversal" else [0]*len(g)
            draws[k].append(np.stack([tracker.read(h.FIRST.coarse(model,cfg,warm,cmd,seed+i,False))[0].numpy()
                                      for seed in (22764,22771)]))
    out={}
    for k,true in goal.items():
        part=use & (h.S.norm(true)>1.5)
        delta=h.S.delta(np.concatenate(draws[k],axis=1),orig)
        passed=(np.isfinite(delta).all(-1) & (h.S.norm(delta)>=1.5) & (h.S.aim(delta,true)>=.85))
        out[k]={"roots":int(part.sum()),"first_correct":passed[:,part].sum(1).tolist()}
    return out


@torch.inference_mode()
def ghosts(model,cfg,reader):
    roots=json.loads((ARM.HERE/"run/frozen_v2.json").read_text())["open_starts"]
    eps=D.load_split(V2)["dev"]
    dream=[]; factual=[]; ended=[]
    h=GHOST.H
    def named(tokens):
        z=tokens.float()
        if hasattr(reader,"matrix"):
            z=z@reader.matrix + reader.bias
        coords,_=ghost_read(reader.ghosts(z),reader.ghost_thresholds[:4],float(reader.ghost_thresholds[4]))
        return coords.isfinite().all(-1).numpy()
    for j,(i,t) in enumerate(roots):
        s=REPLAY.V4.Session(model,cfg,eps,i,t,26654+j)
        keys=D.episode_fields(eps[i])["actions_taken"][t-1:t+h-1]
        frames=[]
        for action in keys:
            obs=s.step(int(action))
            frames.append(obs.periphery)
            if obs.terminal:
                ended.append(dict(index=j,frames=len(frames)))
                break
        present=named(torch.stack(frames))
        observations=D.frames_of(eps[i],t,t+h-1)
        fact=named(model.perception.periphery(torch.from_numpy(observations))[0].cpu())
        factual.append(fact)
        dream.append(np.pad(present,((0,h-len(present)),(0,0))))
    out=GHOST.scores(np.array(dream),np.array(factual))
    old=json.loads((P4.HERE/"run/judge/ghost_guard.json").read_text())
    for k in ("v2","v4"):
        m,f=(np.asarray(x) for x in out["late_rows"])
        ml,fl=(np.asarray(x) for x in old[k]["late_rows"])
        actual=m/np.maximum(f,1)-ml/np.maximum(fl,1)
        out[k+"_compared"]={j:old[k][j] for j in ("first_named_misses","late_named_misses","flicker_per_frame")}
        out[k+"_late_change"]=uncertainty(actual)
    out["early_endings"]=ended
    return out


@torch.inference_mode()
def lifecycle(checkpoint,reader,base):
    STEP.SOURCE.CPS["step4000"]=checkpoint
    STEP.collect("step4000",12,"dev")
    report={}
    for label in ("step2500","step3000","step4000"):
        if label=="step4000":
            check=reader
        else:
            home=REF_RUN if label=="step2500" else RUN
            check=load_reader(home/label/"reader.pt")
        data=torch.load(base/f"{label}-one-step.pt",map_location="cpu",weights_only=True)
        result={}
        for cohort,rows in data.items():
            result[cohort]={}
            for kind in ("real","dream"):
                t=torch.stack([r[kind][-1] for r in rows])
                scores={}
                for r,b in zip(rows,check.read(t),strict=True):
                    STEP.score({**r,"points":r["points"].numpy(),"scared":r["scared"].numpy()},[b],scores)
                result[cohort][kind]=scores
            result[cohort]["roots"]=[(r["episode"],r["t"]) for r in rows]
        if report:
            ref=report["step2500"]
            assert all(ref[k]["roots"]==row["roots"] for k,row in result.items())
        report[label]=result
    return report


@torch.inference_mode()
def events(model,cfg,reader,out):
    eps=D.load_split(V2)
    train, dev = (EVENTS.tape(eps[k]) for k in ("train","dev"))
    old=json.loads((EVENTS.HERE/"events_v4.json").read_text())["panels"]
    tracked=("ready","early_ready","terminal","pre_terminal","fright_onset","fright_offset","fruit_spawn",
             "fruit_exit","pellet_play")
    cohorts={k:[tuple(r) for r in old[k]["rows"]] for k in tracked if k in old}
    fit_rows=EVENTS.train_rows(eps["train"],train)
    def predict_ghosts(x):
        return reader.ghosts(x@reader.matrix+reader.bias if hasattr(reader,"matrix") else x)

    head=SimpleNamespace(ghosts=predict_ghosts,ghost_thresholds=reader.ghost_thresholds)
    save=lambda scores:(out/"event-partial.json").write_text(json.dumps(scores,indent=2)+"\n")
    return EVENTS.judge(model,cfg,P4.warm_short,head,fit_rows,eps,cohorts,dev,save)


@torch.inference_mode()
def rewards(model,cfg):
    eps=D.load_split(cfg)["dev"]
    lookup={e.key:i for i,e in enumerate(eps)}
    prior=json.loads((REWARDS.HERE/"reward_events.json").read_text())["v4"]["events"]
    output={}
    for name,rows in prior.items():
        anchors=[(lookup[r["episode"]],r["frame"]) for r in rows]
        result=REWARDS.evaluate(model,cfg,P4.warm_short,eps,anchors)
        assert all((a["episode"],a["frame"],a["reward"])==(b["episode"],b["frame"],b["reward"])
                   for a,b in zip(rows,result,strict=True))
        output[name]=result
        print(name, sum(r["generated_argmax"] for r in result),len(result), flush=True)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("reader",type=Path)
    p.add_argument("test",choices=("steering","held","ghosts","lifecycle","events","reward-events"))
    p.add_argument("--tag",default="light")
    a=p.parse_args()
    torch.set_num_threads(2)
    out=RUN/"step4000"
    reader=load_reader(a.reader)
    assert reader.world_sha256==T.file_sha256(a.checkpoint)
    if a.test=="lifecycle":
        scores=lifecycle(a.checkpoint,reader,RUN)
    else:
        model,cfg=REPLAY.V4.load(a.checkpoint,REPLAY.CPU)
        if a.test=="steering":
            scores,track=steer(model,cfg,reader)
            np.savez(out/f"steering-{a.tag}-tracks.npz",**track)
        elif a.test=="events":
            scores=events(model,cfg,reader,out)
        elif a.test=="reward-events":
            scores=rewards(model,cfg)
        else:
            scores={"held":held,"ghosts":ghosts}[a.test](model,cfg,reader)
    (out/f"{a.test}-{a.tag}.json").write_text(json.dumps(scores,indent=2)+"\n")


if __name__=="__main__":
    main()
