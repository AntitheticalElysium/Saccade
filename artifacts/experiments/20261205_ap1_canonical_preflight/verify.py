"""Real P1 process restart at the 64-to-256 schedule boundary."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from saccade import train as TR
from saccade.predictive_eye import TRACE,recipe

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"/os.environ.get("SACCADE_EYE_RESTART_RUN","qualified_controller")
SOURCE=HERE.parent/"20261116_p15/run/ckpt_10.pt"


def config():
    ck=torch.load(SOURCE,map_location="cpu",weights_only=False)
    cfg=recipe(ck["cfg"])
    current=TR.load_cfg()
    cfg["memory"]=current["memory"]
    cfg["denoiser"]["past_glimpses"]=True
    cfg["p1"]["frames"]=6144
    cfg["p1"]["checkpoint_every_fraction"]=1/6
    cfg["p1"]["monitor"]["windows"]=2
    cfg["optimizer"]["warmup_frames"]=512
    cfg["fixation"]["predictive_eye"].update(label_after_frames=0,release_after_frames=0,label_interval=1024,
                                            sites=8,bootstrap_sites=4,replay_sites=24,bootstrap_steps=3,head_steps=2)
    return cfg


def fixture(model,controller,monitor):
    assert monitor and controller.initialized
    # Exercise a failed gate at the first checkpoint, followed by accepted
    # promotions. This is synthetic evidence only for process reproducibility.
    rare=-.01 if controller.last_validation_frame<0 else .01
    return dict(visual_lower=.002,rare_reward_lower=rare)


def compare(a,b,where="",differences=None):
    if torch.is_tensor(a):
        assert a.shape==b.shape and a.dtype==b.dtype,where
        if not torch.equal(a,b):
            if a.is_floating_point() and torch.equal(torch.isnan(a),torch.isnan(b)):
                err=float((a.double()-b.double()).nan_to_num().abs().max())
                if err:
                    differences[where]=err
            else:
                differences[where]="unequal"
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b):
            differences[where]="unequal"
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            compare(getattr(a,f.name),getattr(b,f.name),f"{where}.{f.name}",differences)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),where
        for k in a:
            if where=="state" and k in ("log_bytes",):
                continue
            compare(a[k],b[k],f"{where}.{k}",differences)
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),where
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,f"{where}.{i}",differences)
    elif a!=b:
        differences[where]=[a,b]


def report(other="split",name="resume",strict=True):
    exact={}
    fields=("model","opt","streams","carry","cache","record","place","rng","state","fixation_controller")
    for k in fields:
        exact[k]={}
    a,b=[torch.load(OUT/m/"latest.pt",map_location="cpu",weights_only=False) for m in ("uninterrupted",other)]
    assert a["state"]["update"]==b["state"]["update"]==4
    for k in fields:
        compare(a[k],b[k],k,exact[k])
    t=[(OUT/m/"predictive_gaze.bin").read_bytes() for m in ("uninterrupted",other)]
    trace=t[0]==t[1]
    fixed=a["fixation_controller"]
    if OUT.name=="dense_bootstrap":
        # The second cold restart starts from the same update-3 split snapshot.
        for run in ("uninterrupted","split" if other=="repeat" else other):
            first=torch.load(OUT/run/"ckpt_01.pt",map_location="cpu",weights_only=False)["fixation_controller"]
            second=torch.load(OUT/run/"ckpt_02.pt",map_location="cpu",weights_only=False)["fixation_controller"]
            assert first["rung"]==0 and second["rung"]==1 and first["version"]==second["version"]==1
            assert first["anchor"][1].shape[1]==49 and fixed["anchor"][1].shape[1]==49
            assert first["labelled"]==second["labelled"]<fixed["labelled"]
        assert trace and not any(exact[k] for k in fields if k not in ("model","opt"))
    result=dict(trace_exact=trace,rows=len(t[0])//TRACE.itemsize,final_frames=a["state"]["frames"],
                version=fixed["version"],served_version=fixed["served_version"],rung=fixed["rung"],
                counts={k:len(v) for k,v in exact.items()},errors=exact)
    (OUT/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="errors"},flush=True)
    if strict:
        assert trace and not any(exact.values())
    assert fixed["rung"]>=2 and fixed["served_version"]>=2


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("uninterrupted","interrupt","resume","report","repeat","repeat_report"))
    mode=p.parse_args().mode
    OUT.mkdir(parents=True,exist_ok=True)
    if mode=="report":
        report()
        return
    if mode=="repeat_report":
        report("repeat","repeat_resume",strict=False)
        first=torch.load(OUT/"split/latest.pt",map_location="cpu",weights_only=False)
        second=torch.load(OUT/"repeat/latest.pt",map_location="cpu",weights_only=False)
        errors={}
        for k in ("model","opt","streams","carry","cache","record","place","rng","state","fixation_controller"):
            compare(first[k],second[k],k,errors)
        trace=(OUT/"split/predictive_gaze.bin").read_bytes()==(OUT/"repeat/predictive_gaze.bin").read_bytes()
        (OUT/"two_cold_restarts.json").write_text(json.dumps(dict(trace_exact=trace,differences=errors),indent=2)+"\n")
        print("two independent restarts",trace,len(errors),flush=True)
        return
    torch.set_num_threads(2)
    cfg=config()
    path=OUT/("uninterrupted" if mode=="uninterrupted" else "split")
    if mode=="repeat":
        src=path
        path=OUT/"repeat"
        path.mkdir(exist_ok=True)
        shutil.copyfile(src/"ckpt_03.pt",path/"latest.pt")
        for f in ("predictive_gaze.bin","predictive_gaze.jsonl","log.jsonl"):
            shutil.copyfile(src/f,path/f)
    if mode=="resume":
        with (path/"predictive_gaze.bin").open("ab") as f:
            f.write(bytes(TRACE.itemsize))
        with (path/"predictive_gaze.jsonl").open("a") as f:
            f.write('{"orphan":true}\n')
    TR.p1(cfg,19,path,updates=3 if mode=="interrupt" else 4,n_episodes=48,log_every=1,evaluate_eye=fixture)


if __name__=="__main__":
    main()
