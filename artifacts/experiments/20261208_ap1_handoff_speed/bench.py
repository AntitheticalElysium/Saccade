"""Isolated AP1 P1 timing and first-step gradient comparisons."""
import argparse
from importlib import import_module
from pathlib import Path
import json
import time

import numpy as np
import torch
from saccade import train as T, predictive_eye as PE, model as M
from .fork import E, OUT

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"20261205_ap1_canonical_preflight/run/qualified_controller/split/ckpt_03.pt"


def install(names):
    from . import speed
    if tuple(names)==speed.FLAGS:
        speed.install()
        return
    def module(component):
        return import_module("artifacts.experiments.20261208_ap1_speed_"+component)
    if "eye" in names:
        module("eye.fast").install()
    if "rot" in names:
        module("eye.rotary").install()
    if "emod" in names:
        module("eye.modulate").install()
    if "view" in names:
        M.Block.dense_time=import_module("artifacts.experiments.20261206_saccade_cpu_cost.window_attention").dense_time
    if "attn" in names:
        module("attention.fast").install(fused_qk="noq" not in names,strict="loose" not in names)
    if "point" in names or "attn" in names:
        from . import pointwise
        pointwise.install("point" in names, module("attention.fast").spatial if "attn" in names else None,
                          swiglu="noglu" not in names)
    if "sac" in names:
        module("place.selective").install()
    if "mamba" in names:
        module("place.roles").install()


def trial(steps,name,updates,tag,pretrain,monitor):
    torch.set_num_threads(2)
    PE.Head=E.ARM.LookHead
    PE.select_sites=E.ARM.JOINT.sites
    install(name.split("+"))
    ck=E.load(BASE)
    cfg=ck["cfg"]
    cfg["p1"]["frames"]=25_600_000
    cfg["edm"]["shortcut"]["bootstrap_start"]=5000 if pretrain else 0
    recipe=cfg["fixation"]["predictive_eye"]
    recipe.update(label_interval=4096,sites=16,head_steps=4,head="look",label_after_frames=0)
    eye=E.load(E.HERE/"run/train/eye_1500.pt")["eye"]
    eye.update(rung=2,settings=recipe,trace_rows=0,log_bytes=0,published=eye["candidate"],served_version=eye["version"])
    ck["fixation_controller"]=eye
    ck["state"]["next_ckpt"]=1
    ck["provenance"]=T.run_provenance(cfg)
    dest=OUT/f"bench_{steps}_{name}_{tag}"
    dest.mkdir(exist_ok=False)
    T.atomic_checkpoint(ck,dest/"latest.pt")
    del ck,eye
    step=torch.optim.AdamW.step
    rollout=PE.Rollout.__call__
    learn=PE.Controller.learn
    rec=[]
    stage={}
    def mark(fn,key):
        def timed(*args,**kw):
            torch.cuda.synchronize()
            t=time.perf_counter()
            out=fn(*args,**kw)
            torch.cuda.synchronize()
            stage[key]=time.perf_counter()-t
            return out
        return timed
    PE.Rollout.__call__=mark(rollout,"acquire")
    PE.Controller.learn=mark(learn,"teach")
    def opt(self,*args,**kwargs):
        if len(self.param_groups)>1:
            if not rec:
                grads=[p.grad.detach().cpu().float() if p.grad is not None else None
                       for group in self.param_groups for p in group["params"]]
                torch.save(grads,dest/"grad.pt")
            rec.append(dict(stage))
            stage.clear()
        value=step(self,*args,**kwargs)
        if len(self.param_groups)>1:
            torch.cuda.synchronize()
        return value
    torch.optim.AdamW.step=opt
    try:
        world=T.p1(cfg,19,dest,updates=3+updates,steps=steps,n_episodes=48,checkpoints=False,log_every=1)
        rows=list(map(json.loads,(dest/"log.jsonl").read_text().splitlines()))
        assert len(rows)==updates and len(rec)==updates
        times=[r["sec_per_update"] for r in rows[1:]]
        result=dict(variant=name,steps=steps,updates=updates,pretrain=pretrain,mean=float(np.mean(times)),
                    median=float(np.median(times)),times=times,stages=rec,first=rows[0],last=rows[-1],
                    peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if monitor:
            from saccade import data as D
            eps=D.load_split(cfg)["monitor"]
            torch.cuda.synchronize()
            start=time.perf_counter()
            grade=T.monitor(world,cfg,eps,2000)
            torch.cuda.synchronize()
            result.update(monitor_seconds=time.perf_counter()-start,monitor_g1=grade["g1"])
        print(json.dumps({k:v for k,v in result.items() if k not in ("first","last","stages")}),flush=True)
        (dest/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:
        (dest/"latest.pt").unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("steps",type=int)
    p.add_argument("name")
    p.add_argument("tag")
    p.add_argument("--updates",type=int,default=5)
    p.add_argument("--pretrain",action="store_true")
    p.add_argument("--monitor",action="store_true")
    args=p.parse_args()
    trial(**vars(args))
