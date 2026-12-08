"""Run all three test eyes on every frozen world in the adaptation pilot."""
import argparse
import importlib
import json
import sys
import time

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
T=importlib.import_module("artifacts.experiments.20261204_eye_adaptation.train")
R=importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.replay")
OUT=T.OUT
NAMES=("chooser","joint_a","fixed_24")


def save_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def restore(model,name,update):
    path=OUT/name/f"model_{update}.pt"
    state=torch.load(path,map_location=R.DEV,weights_only=True)
    assert state["arm"]==name and state["update"]==update and state["route"]
    assert state["frames"]==16*T.STEPS*update
    model.load_state_dict(state["model"])
    model.eval()


@torch.no_grad()
def monitor(model,cfg,name,update):
    result=T.TR.monitor(model,cfg,T.D.load_split(cfg)["monitor"],512)
    save_json(OUT/f"monitor_{name}_{update}.json",result)
    print("monitor",name,update,result["g1"],flush=True)


@torch.no_grad()
def replay(model,cfg,teacher,heads,name,group,smoke):
    eps,start,anchors,length=R.panel(cfg,group)
    if smoke:
        eps,start,anchors,length=eps[:2],start[:2],anchors[:2],10
    parts=[]
    t0=time.perf_counter()
    for a in range(0,len(eps),6):
        ids=np.arange(a,min(len(eps),a+6))
        parts.append(R.run_batch(model,cfg,teacher,heads,eps,ids,start[ids],anchors[ids],
                                 length,NAMES,None,smoke,None,True))
        print("replay",name,group,ids[-1]+1,len(eps),"GiB",
              torch.cuda.max_memory_allocated()/2**30,"seconds",round(time.perf_counter()-t0,1),flush=True)
    all_={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    np.testing.assert_allclose(all_["policy"].sum(-1),1.,rtol=0,atol=1e-6)
    assert np.isfinite(all_["reward_nll"]).all()
    dest=OUT/f"eval_{name}_{group}{'_smoke' if smoke else ''}.npz"
    tmp=dest.with_suffix(".tmp.npz")
    np.savez(tmp,**all_,start=start,anchor=anchors,names=NAMES,
             sources=np.asarray([R.episode_id(ep) for ep in eps]))
    tmp.replace(dest)


def run(name,smoke):
    torch.set_num_threads(2)
    model,cfg,teacher=R.B.load()
    heads=R.heads()
    if smoke:
        replay(model,cfg,teacher,heads,name,"natural",True)
        return
    if name=="start":
        monitor(model,cfg,name,0)
    else:
        restore(model,name,64)
        monitor(model,cfg,name,64)
        restore(model,name,T.UPDATES)
        monitor(model,cfg,name,T.UPDATES)
    for group in ("natural","event"):
        replay(model,cfg,teacher,heads,name,group,False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("world",choices=("start",*T.ARMS))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args(ARGS)
    run(a.world,a.smoke)
