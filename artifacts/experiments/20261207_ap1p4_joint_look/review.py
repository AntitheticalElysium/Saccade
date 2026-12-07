"""Run the existing behavioral judges into this arm's separate review directory."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import train as T

JUDGE=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.final_checkpoint")
TESTS=("steering","held","ghosts","events","reward-events")


def evaluate(checkpoint, reader, out, tests):
    model,cfg=JUDGE.REPLAY.V4.load(checkpoint,JUDGE.REPLAY.CPU)
    r=JUDGE.load_reader(reader)
    if r.world_sha256!=T.file_sha256(checkpoint):
        raise ValueError("Refit the display reader on this exact checkpoint before judging")
    out.mkdir(parents=True,exist_ok=True)
    for name in tests:
        if name=="steering":
            result,tracks=JUDGE.steer(model,cfg,r)
            np.savez(out/"steering-tracks.npz",**tracks)
        elif name=="events":
            result=JUDGE.events(model,cfg,r,out)
        elif name=="reward-events":
            result=JUDGE.rewards(model,cfg)
        else:
            result={"held":JUDGE.held,"ghosts":JUDGE.ghosts}[name](model,cfg,r)
        (out/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("reader",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tests",nargs="+",choices=TESTS,default=TESTS)
    args=p.parse_args()
    torch.set_num_threads(2)
    evaluate(args.checkpoint,args.reader,args.out,args.tests)


if __name__=="__main__":
    main()
