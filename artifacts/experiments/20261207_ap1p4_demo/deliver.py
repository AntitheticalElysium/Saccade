"""Render the stopped world and a matched before/after comparison using the full display fits."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .checkpoint_audit import REPLAY, RUN
from .play import Display, OVERLAY, load_reader
from .pellet_stability import PelletDisplay
from .temporal import REFIT

RENDER=importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.render")
EXP=RUN.parent.parent
BUNDLE=EXP/"20261207_display_bundle/run"
LABEL="step4000"
BASE_READER=BUNDLE/"v4_ckpt10/display_ghosts.pt"
FULL_READER=BUNDLE/"ft4000/display_ghosts.pt"


def source(label,mode,reader):
    directory=RUN/label
    meta=json.loads((directory/(mode+".json")).read_text())
    if meta["checkpoint_sha256"]!=reader.world_sha256:
        raise ValueError("The display reader belongs to another world")
    return directory,meta


@torch.inference_mode()
def score(label,mode,reader,cfg):
    directory,meta=source(label,mode,reader)
    dev=D.load_split(cfg)["dev"]
    out=[]
    for i,row in enumerate(meta["rows"]):
        begin,n=row["prefix"],row["frames"]
        ep=dev[row["index"]]
        assert ep.key==row["episode"]
        with np.load(directory/f"{mode}-{i}.npz") as tape:
            decoded=REFIT.P.decode(reader,torch.from_numpy(tape["periphery"]))
        truth=[REFIT.P.pixels(f) for f in D.frames_of(ep,begin,begin+n-1)]
        phase=D.episode_fields(ep)["game_state"][begin:begin+n].numpy()
        out.append({**row,"scores":REFIT.P.stats(truth,decoded,phase==0),
                    "pred_phase":[a[-1] for a in decoded],"actual_phase":phase.tolist()})
    return out


def take(label,mode,reader,segment,remake,pellets=None,gaze=False):
    directory,meta=source(label,mode,reader)
    row=meta["rows"][segment]
    display=Display(reader,remake,row["level"],pellets=pellets)
    with np.load(directory/f"{mode}-{segment}.npz") as tape:
        display.reset(SimpleNamespace(score=row["initial_score"],initial_tokens=torch.from_numpy(tape["initial"])))
        frames=[display.pixels(False)]
        for z,r,fix in zip(tape["periphery"],tape["rewards"],tape["looks"],strict=True):
            display.render(torch.from_numpy(z),r)
            frames.append(OVERLAY.outline(display.frame,*fix) if gaze else display.frame)
        return row,tape["keys"],frames


def start_video(path,width,fps=10):
    return subprocess.Popen(["ffmpeg","-y","-v","error","-threads","1","-filter_threads","1",
                             "-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x340","-r",str(fps),"-i","pipe:",
                             "-vf","scale=iw*2:ih*2:flags=neighbor","-c:v","libx264","-threads","1",
                             "-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)


def movies(out,base,final,mode):
    remake=RENDER.Remake(1,0)
    full=start_video(out/"matched-comparison.mp4",688)
    solo=start_video(out/"final-demo.mp4",224)
    visuals=(
        ("v4base","uniform",base,"V4 before fine-tune","Uniform looks"),
        (LABEL,"uniform",final,"4,000 updates","Uniform looks"),
        (LABEL,"eye20",final,"4,000 updates","Published eye at 20%"),
    )
    dots=FULL_READER.with_name("pellet-qualified.pt")
    stabilized=PelletDisplay(final,dots) if dots.exists() else None
    spacer=np.zeros((340,8,3),np.uint8)
    keynames=("RELEASE","UP","LEFT","DOWN","RIGHT")
    try:
        for segment in (0,1,3):
            candidates=[take(l,m,r,segment,remake) for l,m,r,_,_ in visuals]
            _,keys,demo=take(LABEL,mode,final,segment,remake,stabilized,gaze=True)
            for j in range(len(keys)+1):
                groups=[]
                name="Real starting frame" if j==0 else f"Start {segment+1}  Key {keynames[keys[j-1]]}"
                for idx,((label,m,reader,title,sub),(meta,tape,frames)) in enumerate(zip(visuals,candidates,strict=True)):
                    origin=candidates[0][0]
                    assert (meta["episode"],meta["prefix"],meta["seed"])==(origin["episode"],origin["prefix"],origin["seed"])
                    np.testing.assert_array_equal(tape,keys)
                    if idx!=0:
                        groups.append(spacer)
                    groups.append(RENDER.compose(frames[min(j,len(frames)-1)],title,sub,name,j>=len(frames)))
                full.stdin.write(np.concatenate(groups,axis=1).tobytes())
                policy="Published eye at 20%" if mode=="eye20" else "Uniform looks"
                solo.stdin.write(RENDER.compose(demo[min(j,len(demo)-1)],"Saccade imagination",policy,name,j>=len(demo)).tobytes())
    finally:
        remake.close()
        result=[]
        for pipe in (solo,full):
            pipe.stdin.close()
            result.append(pipe.wait())
        if any(result):
            raise RuntimeError(f"Video encoder return codes {result}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=("score","render"))
    p.add_argument("--mode",choices=("uniform","eye20"),default="uniform")
    a=p.parse_args()
    torch.set_num_threads(1)
    base,final=(load_reader(f) for f in (BASE_READER,FULL_READER))
    out=RUN/LABEL
    if a.job=="render":
        movies(out,base,final,a.mode)
        return
    native=REPLAY.STEM/"regraded/ckpt_33.pt"
    cfg=torch.load(native,map_location="cpu",mmap=True,weights_only=False)["cfg"]
    results={}
    for label,mode,r in (("v4base","uniform",base),(LABEL,"uniform",final),(LABEL,"eye20",final)):
        results[f"{label}_{mode}"]=score(label,mode,r,cfg)
    (out/"full-replay-scores.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
