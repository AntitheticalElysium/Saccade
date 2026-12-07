"""Measure the actual display on identical motion, contact and negative-control tapes."""
import argparse
from collections import Counter
from importlib import import_module
import torch
import numpy as np
import json
from .samples import T,OUT
from .cache import OLD
from .check import load
from .phase import predict
from .interaction import predict_pair,Interaction
from .features import features

def xy(r):
    return OLD.coords(r)

def distance(a,b):
    return T.TRACK.distance(a,b)

def tracks(pred,old_phase,truth,actual):
    phase=np.array([r["phase"] for r in pred])
    x=np.array([xy(r) for r in pred])
    active=phase==0
    visible=np.isfinite(x[...,0])
    both=active[1:]&active[:-1]
    steps=distance(x[1:],x[:-1])
    d=dict(frames=len(x),active=int(active.sum()),visible=int((visible[:,0]&active).sum()),
           moving=int(((steps[:,0]>1.5)&both&(steps[:,0]<=16)).sum()),
           still=int(((steps[:,0]<.5)&both).sum()),death_frames=int((phase==2).sum()),
           ready_frames=int((phase==1).sum()))
    starts=np.flatnonzero((phase[1:]==2)&(phase[:-1]!=2))+1
    d["death_onsets"]=len(starts)
    d["death_with_contact"]=0
    d["brief_death"]=0
    d["any_contact"]=0
    for t in starts:
        win=x[max(0,t-2):t+1]
        d["death_with_contact"]+=int(np.any(distance(win[:,:1],win[:,1:])<=13))
        d["brief_death"]+=int(np.any(phase[t:t+5]!=2))
    touches=np.any(distance(x[:,:1],x[:,1:])<=13,axis=1) & np.array([not r["frightened"] for r in pred])
    entered=np.flatnonzero(touches[1:]&~touches[:-1]&active[:-1])+1
    d["any_contact"]=len(entered)
    d["contact_then_death"]=sum(int(np.any(phase[t:t+3]==2)) for t in entered)
    for j,kind in enumerate(("player","ghosts")):
        s=slice(1,None) if j else slice(0,1)
        d[kind+"_jumps"]=int(((steps[:,s]>16)&both[:,None]).sum())
        d[kind+"_fast"]=int(((steps[:,s]>10)&both[:,None]).sum())
        d[kind+"_visible_steps"]=int((np.isfinite(steps[:,s])&both[:,None]).sum())
        d[kind+"_switches"]=int(((visible[:-1,s]!=visible[1:,s])&both[:,None]).sum())
        d[kind+"_missing"]=int((~visible[:,s]&active[:,None]).sum())
        d[kind+"_reappear"]=0
        d[kind+"_far"]=0
        for k in range(5)[s]:
            ids=np.flatnonzero(active&visible[:,k])
            gap=np.diff(ids)
            leap=distance(x[ids[:-1],k],x[ids[1:],k])
            d[kind+"_reappear"]+=int(((gap>1)&(gap<=7)&(leap>16)).sum())
            d[kind+"_far"]+=int(((gap>1)&(gap<=7)&(leap>32)).sum())
    if truth is not None:
        real=actual==0
        y=truth
        change=distance(y[1:,0],y[:-1,0])
        true_move=real[1:]&real[:-1]&(change>1.5)&(change<14)
        d["true_move"]=int(true_move.sum())
        d["frozen_when_moving"]=int((true_move&((steps[:,0]<.5)|~both|~np.isfinite(steps[:,0]))).sum())
        dy=y[1:,0]-y[:-1,0]; dx=x[1:,0]-x[:-1,0]
        aligned=(dx*dy).sum(-1)>.80*(steps[:,0]*change)
        d["right_move"]=int((true_move&both&(steps[:,0]>1.5)&aligned).sum())
        d["phase_correct"]=int((actual==phase).sum())
        on=np.flatnonzero((actual[1:]==2)&(actual[:-1]==0))+1
        d["true_death"]=len(on)
        d["timely"]=sum(int(np.any(abs(starts-i)<=2)) for i in on)
        d["false_death"]=sum(int(np.all(abs(on-i)>2)) for i in starts)
        for j,kind in enumerate(("player","ghosts")):
            s=slice(1,None) if j else slice(0,1)
            d[kind+"_within8"]=int(((distance(x[:,s],y[:,s])<=8)&real[:,None]).sum())
            d[kind+"_false"]=int((~np.isfinite(y[:,s,0])&visible[:,s]&real[:,None]).sum())
    return d


def variant(mode,data,reader):
    if mode.startswith("response"):
        from .response import Presentation
        display=Presentation(reader,T.SUP/"phase-reader.pt",mode)
        seq=[]
        for t,r in enumerate(data["rows"]):
            h=data["h"][t-1] if t and data["h"] is not None else None
            event=data["event"][t]
            if "onset" in mode and event is not None and display.life.phase==0:
                event=(event+data["onset"][t])/2 if "mix" in mode else data["onset"][t]
            if "precise" in mode and event is not None and display.life.phase==0:
                event=(event+data["precise"][t])/2 if "mix" in mode else data["precise"][t]
            seq.append(display.step(r,h,data["terminal"] and t==len(data["rows"])-1,
                                    lambda:data["evidence"][t],data["gru"][t],event))
        return seq
    life=OLD.LIFE.Lifecycle(True,T.SUP/"phase-reader.pt",reader)
    identity=OLD.ID.IdentityGuard(cautious=True)
    last=T.PLAY.DisplayContinuity()
    tracker=T.TRACK.ActorTracks()
    out=[]
    for t,source in enumerate(data["rows"]):
        options=lambda:data["evidence"][t]
        h=data["h"][t-1] if t and data["h"] is not None else None
        row=last.phase_evidence(source)
        if "learned" in mode:
            from .policy import phase_decision
            selected,immediate=phase_decision(data["gru"][t],data["event"][t],life.phase,
                                              "delay" in mode,"strict" in mode)
            if "visible" in mode and life.phase==0 and selected==2:
                from .policy import near
                if not (near(row) or any(near(r) for r in out[-2:])):
                    selected,immediate=0,False
            row={**row,"phase":selected}
            if immediate:
                life.pending=2
                life.pending_count=1
                life.pending_actors=None
        if "gru" in mode:
            row={**row,"phase":int(data["gru"][t].argmax())}
        if "fused" in mode:
            from .readout import revise_phase
            cut=.5 if "low" in mode else .85 if "high" in mode else .7
            row=revise_phase(row,data["gru"][t],data["risk"][t],life.phase,cut)
            if "direct" in mode and row["phase"]==2 and life.phase==0 and data["risk"][t]>=cut:
                life.pending=2
                life.pending_count=1
                life.pending_actors=None
        proposed=tracker.step(row,options)
        if "snap" in mode:
            old=last.actors[0].last
            if old is None or (row["pac"] is not None and distance(old,row["pac"])<=14):
                proposed={**proposed,"pac":row["pac"]}
        if "ghost" in mode:
            from .tracking import associate
            proposed=associate(row,proposed,last,options)
        if "skip" in mode:
            proposed={**proposed,"pac":row["pac"]}
        if "quick" in mode:
            from .policy import player_update
            proposed=player_update(row,proposed,last,options)
        if "nearby" in mode:
            from .policy import local_motion
            proposed=local_motion(row,proposed,last,options)
        if "single" in mode:
            proposed=row
        state=life.update(proposed,h,t==len(data["rows"])-1 and data["terminal"])
        state=identity.apply(state,options)
        state=last.step(state,options)
        out.append(state)
    return out


def trainmodel(name):
    ck=torch.load(OUT/f"{name}.pt",weights_only=True)
    model=Interaction(ck["history"])
    model.load_state_dict(ck["weights"])
    return model.eval()


def data_for(reader,label,k,gru,risk):
    data=torch.load(OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False)
    n=len(data["rows"])
    data["gru"]=predict(gru,data["p"],[0,n]).numpy()
    if label=="real":
        z,_=features(reader,data["p"],"cpu")
    else:
        z=torch.load(OUT/f"long{k}.pt",weights_only=True)["pair"]
    data["risk"]=predict_pair(risk,z,[0,n])
    return data


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--modes",nargs="+",default=["old","skip","single","gru","gru_skip"])
    parser.add_argument("--risk",default="track")
    parser.add_argument("--phase",default="gru")
    parser.add_argument("--ids",type=int,nargs="+",default=list(range(6)))
    args=parser.parse_args()
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    gru=load(args.phase)
    risk=trainmodel(args.risk)
    result={}
    for label in ("real","dream"):
        controls={m:Counter() for m in args.modes}
        result[label]={}
        for k in args.ids:
            data=data_for(reader,label,k,gru,risk)
            report={}
            for mode in args.modes:
                out=variant(mode,data,reader)
                report[mode]=tracks(out,None,data["truth"] if label=="real" else None,data["phase"])
                controls[mode].update(report[mode])
            result[label][k]=report
            print(label,k,flush=True)
        print(json.dumps(controls),flush=True)
        (OUT/f"{args.name}.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
