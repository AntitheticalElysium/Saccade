"""Warm real-trainer timing from a common synthetic smoke checkpoint."""
import argparse
from pathlib import Path
import shutil

import torch

from saccade import train as TR

OUT=Path(__file__).resolve().parent/"run"
SOURCE=OUT/"qualified_controller/split"


def main(steps,mode,updates):
    torch.set_num_threads(2)
    source=SOURCE/"ckpt_03.pt"
    state=torch.load(source,map_location="cpu",weights_only=False)
    cfg=state["cfg"]
    cfg["p1"]["frames"]=25_600_000
    cfg["edm"]["shortcut"]["bootstrap_start"]=0
    if mode=="uniform":
        cfg["fixation"]={}
        state["fixation_controller"]=None
    else:
        settings=cfg["fixation"]["predictive_eye"]
        settings["label_interval"]=4096
        settings["sites"]=16
        settings["head_steps"]=4
        state["fixation_controller"]["settings"]=settings
        state["fixation_controller"]["rung"]=4
    state["state"]["next_ckpt"]=1
    state["provenance"]=TR.run_provenance(cfg)
    path=OUT/f"timing_{steps}_{mode}"
    path.mkdir(parents=True,exist_ok=True)
    if (path/"log.jsonl").exists():
        raise RuntimeError("Timing directory already contains results")
    TR.atomic_checkpoint(state,path/"latest.pt")
    if mode=="learned":
        for name in ("predictive_gaze.bin","predictive_gaze.jsonl"):
            shutil.copyfile(SOURCE/name,path/name)
    del state
    TR.p1(cfg,19,path,updates=3+updates,steps=steps,n_episodes=48,checkpoints=False,log_every=1)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("steps",type=int,choices=(64,256))
    p.add_argument("mode",choices=("learned","uniform"))
    p.add_argument("--updates",type=int,default=6)
    a=p.parse_args()
    main(a.steps,a.mode,a.updates)
