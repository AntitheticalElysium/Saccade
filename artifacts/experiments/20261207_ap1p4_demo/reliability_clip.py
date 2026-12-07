"""Show the same inputs through native and stabilized sampling."""
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .deliver import FULL_READER, RENDER, start_video
from .pellet_stability import PelletDisplay
from .play import Display, load_reader
from .sampling_stability import OUT, STOP, specs


def read(path):
    return {k: v for k, v in np.load(path).items()}


def main():
    torch.set_num_threads(1)
    cfg=torch.load(STOP,map_location="cpu",weights_only=False,mmap=True)["cfg"]
    episodes=D.load_split(cfg)["dev"]
    rows={r[0]:r[1:] for r in specs(episodes)}
    reader=load_reader(FULL_READER)
    remake=RENDER.Remake(1,0)
    movie=start_video(OUT/"same-keys-stability.mp4",456)
    spacer=np.zeros((340,8,3),np.uint8)
    try:
        for name in ("opening","tape_0"):
            i,prefix,_,_=rows[name]
            f=D.episode_fields(episodes[i])
            level=int(f["level"][prefix-1])
            score=round(float(f["rewards"][:prefix-1].sum()))
            views=[read(OUT/f"{m}-{name}.npz") for m in ("native","noise96")]
            np.testing.assert_array_equal(views[0]["keys"],views[1]["keys"])
            np.testing.assert_allclose(views[0]["initial"],views[1]["initial"],atol=0,rtol=0)
            frames=[]
            for t in views:
                dots=PelletDisplay(reader,FULL_READER.with_name("pellet-qualified.pt"))
                d=Display(reader,remake,level,pellets=dots)
                d.reset(SimpleNamespace(score=score,initial_tokens=torch.from_numpy(t["initial"])))
                samples=[d.frame]
                for q,y in zip(t["periphery"],t["rewards"],strict=True):
                    d.render(torch.from_numpy(q),float(y))
                    samples.append(d.frame)
                frames.append(samples)
            for k,(a,b) in enumerate(zip(*frames,strict=True)):
                label="Level-one opening" if name=="opening" else "Matched mid-game replay"
                key=("Release","Up","Left","Down","Right")[views[0]["keys"][k-1]] if k else "Real starting frame"
                l=RENDER.compose(a,"Native sampling",label,key,False)
                r=RENDER.compose(b,"Stable sampling",label,key,False)
                movie.stdin.write(np.concatenate((l,spacer,r),axis=1).tobytes())
    finally:
        movie.stdin.close()
        status=movie.wait()
        remake.close()
    if status:
        raise RuntimeError(f"Encoder exited with {status}")


if __name__=="__main__":
    main()
