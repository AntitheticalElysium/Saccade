"""Render an identical frozen tape through the original and qualified pellet readers."""
import argparse
import json
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .compare import R
from .play import Display, OVERLAY, load_reader
from .pellet_stability import PelletDisplay
from .temporal import REFIT, RUN


def encode(path, n):
    size = 224 if n == 1 else 456
    return subprocess.Popen(["ffmpeg","-y","-v","error","-threads","1","-filter_threads","1",
        "-f","rawvideo","-pix_fmt","rgb24","-s",f"{size}x340","-r","10","-i","-","-vf","scale=iw*2:ih*2:flags=neighbor",
        "-c:v","libx264","-threads","1","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)


def capture(label, mode, segments, out):
    source = (REFIT.HERE / "run") if label=="step2500" else RUN
    r = load_reader(RUN/label/"reader.pt")
    dot = PelletDisplay(r,RUN/label/"pellet-qualified.pt")
    metadata = json.loads((source/label/(mode+".json")).read_text())
    assert r.world_sha256 == metadata["checkpoint_sha256"]
    remake = R.Remake(1,0)
    preview = encode(out / "pellet-side-by-side.mp4",2)
    eye = encode(out / "dream-crops.mp4",1) if mode=="eye20" else None
    spacer=np.zeros((340,8,3),np.uint8)
    try:
        for j in segments:
            info=metadata["rows"][j]
            a,b=Display(r,remake,info["level"]),Display(r,remake,info["level"],pellets=dot)
            with np.load(source/label/f"{mode}-{j}.npz") as tape:
                init=SimpleNamespace(score=info["initial_score"],initial_tokens=torch.from_numpy(tape["initial"]))
                a.reset(init)
                b.reset(init)
                coin=np.random.default_rng(info["seed"]+42291).random(len(tape["keys"]))<.2
                names=("Release","Up","Left","Down","Right")
                for i,(tokens,look,key,reward) in enumerate(zip(tape["periphery"],tape["looks"],tape["keys"],tape["rewards"])):
                    a.render(torch.from_numpy(tokens),reward)
                    b.render(torch.from_numpy(tokens),reward)
                    k=f"Start {j+1}  Frame {i+1:03d}  Key {names[key]}"
                    line=(R.compose(a.frame,"Original pellet read","Same frozen world",k,False),
                          spacer,
                          R.compose(b.frame,"Stabilized pellet read","Same frozen world",k,False))
                    preview.stdin.write(np.concatenate(line,axis=1).tobytes())
                    if eye is not None:
                        frame = OVERLAY.outline(b.frame,*look) if coin[i] else b.frame.copy()
                        if not coin[i]:
                            r0,c0=look
                            x,y=32*(c0-1)-32,32*(r0-1)
                            cv2.rectangle(frame,(x,y),(x+95,y+95),(95,176,220),1)
                        eye.stdin.write(R.compose(frame,"Dream gaze at 20%","Learned draw" if coin[i] else "Uniform draw",k,False).tobytes())
    finally:
        remake.close()
        for p in (preview,eye):
            if p:
                p.stdin.close()
                if p.wait():
                    raise RuntimeError("Preview video encoding failed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label",default="step3000")
    p.add_argument("--mode",choices=("uniform","eye20"),default="eye20")
    p.add_argument("--segments",nargs="+",type=int,default=[0,3])
    a=p.parse_args()
    torch.set_num_threads(1)
    capture(a.label,a.mode,a.segments,RUN/a.label)


if __name__=="__main__":
    main()
