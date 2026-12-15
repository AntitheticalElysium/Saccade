"""Bounded CPU check of live action input on the archived secondary steering panels."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.world import WorldSession,load_world

from .rehearse import EXPS,F,HERE,S

AUDIT=importlib.import_module("artifacts.experiments.20261206_v3_result_audit.pairing")
J=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
POS=EXPS/"20261204_pacman_corpus_v2/run/positions_v2.npz"
HELD=EXPS/"20261205_pacman_canonical/run/held_panel.json"
JUNC=EXPS/"20261206_ap1_pacman_v3/junctions_dev.json"


def warm(model,cfg,episodes,e,t,seed):
    """Native session with the 48 preceding real frames and the first action still pending."""
    length=min(48,t)
    original=D.gather
    def slice_history(episodes,rows):
        translated=[[(i,u,time+t-length,j,k) for i,u,time,j,k in row] for row in rows]
        batch=original(episodes,translated)
        batch["first"][:,0]=True
        batch["prev_action"][:,0]=-1
        batch["reward"][:,0]=0.
        batch["terminated"][:,0]=False
        return batch
    with patch.object(D,"gather",slice_history):
        return WorldSession(model,cfg,episodes,e,length,seed)


@torch.inference_mode()
def trace(world,tracker,keys):
    world=F.fork(world)
    result=np.full((len(keys),2),np.nan)
    for i,k in enumerate(keys):
        v=world.step(int(k))
        result[i]=tracker.read(v.periphery[None])[0][0].numpy()
        if world.terminal:
            break
    return result


def correct(v,ref,angle=.85):
    return bool(np.isfinite(v).all() and S.norm(ref)>=1.5 and S.norm(v)>=1.5 and S.aim(v,ref)>=angle)


def do_held(model,cfg,split,tracker,pos,q,j):
    e,t=q["index"],q["frame"]
    assert split[e].key==q["key"]
    past=pos(split[e])[t-2:t]
    prior=S.delta(past[1],past[0])
    world=warm(model,cfg,split,e,t,13016+j)
    command=max(q["options"],key=lambda x:x[1])[0]
    actual=np.asarray(q["real"][command],float)[:10,:2]
    idle=np.asarray(q["real"]["0"],float)[:10,:2]
    expect=S.delta(actual[0],past[1])
    first_movement=S.delta(idle[0],past[1])
    pred=trace(world,tracker,[int(command)]*10)
    neutral=trace(world,tracker,[0]*10)
    out={"key":q["key"],"reversal":bool(S.norm(prior)>=1.5 and S.norm(expect)>=1.5 and S.aim(prior,expect)<=-.85),
         "right":correct(S.delta(pred[0],past[1]),expect),"no_key_same_direction":correct(S.delta(neutral[0],past[1]),expect),
         "both_right":correct(S.delta(pred[0],past[1]),expect) and correct(S.delta(neutral[0],past[1]),first_movement),
         "within8":(S.norm(S.delta(pred,actual))<=8).tolist(),"neutral_on_held":(S.norm(S.delta(neutral,actual))<=8).tolist()}
    return out


def open_turn(p,s):
    a,b,c=p[s-2:s+1]
    horizontal=abs(b[0]-a[0])>abs(b[1]-a[1])
    px,py=(c[0],b[1]) if horizontal else (b[0],c[1])
    col,row=int((px-32)//8),int(py//8)
    dx,dy=(int(np.sign(b[0]-a[0])),0) if horizontal else (0,int(np.sign(b[1]-a[1])))
    return bool(J.floor(col+dx,row+dy))


def do_junction(model,cfg,split,tracker,pos,q,j):
    e,t=int(q["e"]),int(q["s"])
    path=pos(split[e])
    anchor=path[t-1]
    expect=S.delta(path[t],anchor)
    world=warm(model,cfg,split,e,t,13081+j)
    tape=D.episode_fields(split[e])["actions_taken"][t-1:t+1].tolist()
    keyed=trace(world,tracker,tape)
    neutral=trace(world,tracker,[0,0])
    return {"key":split[e].key,"frame":t,"right":correct(S.delta(keyed[0],anchor),expect,.7),
            "no_key_same_direction":correct(S.delta(neutral[0],anchor),expect,.7)}


def paired(a,b,metric):
    u=np.asarray([z[metric] for z in a],float)
    v=np.asarray([z[metric] for z in b],float)
    ids=np.asarray([z["key"] for z in a])
    assert np.array_equal(ids,[z["key"] for z in b])
    keys=np.unique(ids)
    count=np.array([(ids==k).sum() for k in keys])
    change=np.array([(v-u)[ids==k].sum() for k in keys])
    draw=np.random.default_rng(13231).integers(len(keys),size=(10000,len(keys)))
    ci=np.quantile(change[draw].sum(1)/count[draw].sum(1),[.025,.975])
    return {"count":len(u),"v2":int(u.sum()),"v3":int(v.sum()),"difference":[float((v-u).mean()),*ci.tolist()]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    starts=[]
    seen=set()
    for x in json.loads(HELD.read_text()):
        if x["key"] not in seen:
            seen.add(x["key"]); starts.append(x)
    pos_tape=np.load(POS)
    values=pos_tape["pos"]
    offsets=dict(zip(pos_tape["keys"],np.r_[0,np.cumsum(pos_tape["lengths"])]))
    pos=lambda e:values[offsets[e.key]:offsets[e.key]+e.T+1]
    began=perf_counter()
    result={}
    for name,base in (("v2",AUDIT.V2),("v3",AUDIT.V3)):
        model,cfg=load_world(base/"world/ckpt_10.pt",torch.device("cpu"))
        tracker=AUDIT.DIAG.Tracker().eval()
        tracker.load_state_dict(torch.load(base/"diagnose/readers.pt",weights_only=True,map_location="cpu")["tracker"])
        splits=D.load_split(cfg)
        dev,final=splits["dev"],splits["final"]
        junc=[r for r in json.loads(JUNC.read_text()) if open_turn(pos(dev[r["e"]]),r["s"])]
        if args.smoke:
            junc=junc[:1]
        lead=starts[:1] if args.smoke else starts
        held_rows=[]
        for j,x in enumerate(lead):
            held_rows.append(do_held(model,cfg,final,tracker,pos,x,j))
            if j%12==0:
                print(name,"held",j+1,"/",len(lead),"s",round(perf_counter()-began),flush=True)
        result[name]={"held":held_rows,
                      "junctions":[do_junction(model,cfg,dev,tracker,pos,x,j) for j,x in enumerate(junc)]}
        print(name,"complete",round(perf_counter()-began),flush=True)
    compare={}
    for mode in ("held","junctions"):
        a,b=(result[n][mode] for n in ("v2","v3"))
        compare[mode]={f:paired(a,b,f) for f in ("right","no_key_same_direction")}
        if mode=="held":
            compare[mode]["within8_at_five"]={name:sum(x["within8"][4] for x in result[name][mode]) for name in result}
            compare[mode]["within8_at_ten"]={name:sum(x["within8"][9] for x in result[name][mode]) for name in result}
            if any(z["reversal"] for z in a):
                compare[mode]["reversals_only"]=paired([x for x in a if x["reversal"]],[x for x in b if x["reversal"]],"right")
    report={"native":True,"warm_frames":48,"rows":result,"comparison":compare,"wall_s":perf_counter()-began}
    name="secondary_smoke.json" if args.smoke else "secondary.json"
    (HERE/name).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(compare,indent=2),flush=True)


if __name__=="__main__":
    main()
