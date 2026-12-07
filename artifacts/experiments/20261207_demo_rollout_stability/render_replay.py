"""Render identical input tapes with the original and tested frozen samplers."""
import argparse
import importlib
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .motion_rank import DEMO, RUN
from .proposals import PLAY
from .study import TRACK

VIDEO=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.deliver")
PELLETS=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.pellet_stability")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--mode",default="steer")
    parser.add_argument("--eval",default="long-baseline-steer-guarded.json")
    parser.add_argument("--left",default="baseline")
    parser.add_argument("--left-group")
    parser.add_argument("--solo",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    cfg=torch.load(DEMO.STOP,map_location="cpu",mmap=True,weights_only=False)["cfg"]
    eps=D.load_split(cfg)["dev"]
    meta=json.loads((RUN/args.eval).read_text())
    group=args.eval.split("-")[0]
    item=next(r for r in meta[args.mode] if r["case"]==args.case)
    fields=D.episode_fields(eps[item["index"]]); p=item["prefix"]
    level=int(fields["level"][p-1]); score=int(fields["rewards"][:p-1].sum())
    reader=PLAY.load_reader(DEMO.FULL_READER)
    supplement=PLAY.Supplement(reader,DEMO.OUT/"hidden-reader-480.pt")
    scene=VIDEO.RENDER.Remake(level,0)
    title=f"{group}-{args.mode}-{args.case}"
    path=RUN/f"{title}{'-full' if args.solo else ''}.mp4"
    movie=VIDEO.start_video(path,224 if args.solo else 456,fps=6)

    def setup(trace):
        dots=PELLETS.PelletDisplay(reader,DEMO.FULL_READER.with_name("pellet-qualified.pt"))
        d=PLAY.Display(reader,scene,level,pellets=dots,supplement=supplement,tracks=TRACK.ActorTracks())
        d.reset(SimpleNamespace(score=score,initial_tokens=torch.from_numpy(trace["initial"])))
        return d

    try:
        modes=[args.mode] if args.solo else [args.left,args.mode]
        data=[]
        for j,mode in enumerate(modes):
            source=args.left_group if j==0 and not args.solo and args.left_group else group
            with np.load(RUN/f"{source}-{mode}-{args.case}.npz") as t:
                data.append({k:t[k] for k in t.files})
        views=list(map(setup,data))
        spacer=np.zeros((340,8,3),np.uint8)
        n=min(len(t["keys"]) for t in data)
        if not args.solo:
            np.testing.assert_array_equal(data[0]["keys"][:n],data[1]["keys"][:n])
        for i in range(n):
            frames=[]
            titles=["Saccade imagination"] if args.solo else ["Single sample","Selected Saccade sample"]
            for d,t,title in zip(views,data,titles,strict=True):
                d.render(torch.from_numpy(t["periphery"][i]),t["rewards"][i],torch.from_numpy(t["physical"][i]))
                key=PLAY.COMMANDS[int(t["keys"][i])]
                subtitle="Recorded commands" if args.solo else "Same recorded inputs"
                frames.append(VIDEO.RENDER.compose(d.frame,title,subtitle,f"{i+1} / {n}   Sent {key}",False))
            pixels=frames[0] if args.solo else np.concatenate((frames[0],spacer,frames[1]),1)
            movie.stdin.write(pixels.tobytes())
    finally:
        scene.close()
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError("Could not encode the comparison")
    print(path,flush=True)


if __name__=="__main__":
    main()
