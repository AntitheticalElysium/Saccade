"""Watch the same generated death with and without lifecycle presentation."""
import importlib

import numpy as np
import torch

from .presentation import Lifecycle
from .probe import DEMO, P, S, RUN
from .replay import displays

LAST=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.motion_rank")
VIDEO=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.deliver")
PELLETS=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.pellet_stability")


def main():
    torch.set_num_threads(1)
    reader=P.PLAY.load_reader(DEMO.FULL_READER)
    sup=P.PLAY.Supplement(reader,DEMO.OUT/"hidden-reader-480.pt")
    p=LAST.RUN/"long_actor_priority-constrained-episode_46.npz"
    with np.load(p) as z:
        periphery, physical, keys, rewards = (z[k] for k in ("periphery","physical","keys","rewards"))
        initial=z["initial"]
    views=displays(reader,periphery,physical)
    decorated=np.asarray([r["phase"] for r in views["latent"]]); original=np.asarray([r["phase"] for r in views["old"]])
    real_transition=np.flatnonzero((decorated[:-1]==2)&(decorated[1:]==1)&(original[1:]==2))
    if not len(real_transition):
        raise RuntimeError("The replay has no recovered READY while the old view remains in death")
    pivot=int(real_transition[0])+1
    begin,end=max(0,pivot-38),min(len(periphery),pivot+35)
    renderer=VIDEO.RENDER.Remake(1,0)
    films=[]
    movie=VIDEO.start_video(RUN/"death-restart-comparison.mp4",456,fps=6)

    def setup(life):
        dots=PELLETS.PelletDisplay(reader,DEMO.FULL_READER.with_name("pellet-qualified.pt"))
        return P.PLAY.Display(reader,renderer,1,pellets=dots,supplement=sup,tracks=S.TRACK.ActorTracks(),lifecycle=life)

    try:
        from types import SimpleNamespace

        for view,title in ((setup(None),"Previous display"),(setup(Lifecycle(supplement=True)),"Lifecycle display")):
            view.reset(SimpleNamespace(score=0,initial_tokens=torch.from_numpy(initial)))
            segment=[]
            for i in range(end):
                view.render(torch.from_numpy(periphery[i]),float(rewards[i]),torch.from_numpy(physical[i]))
                if i>=begin:
                    stamp=f"Frame {i+1}  ·  {P.PLAY.COMMANDS[keys[i]]}"
                    segment.append(VIDEO.RENDER.compose(view.frame,title,"Same Saccade output",stamp,False))
            films.append(segment)
        spacer=np.zeros((340,8,3),np.uint8)
        for a,b in zip(*films,strict=True):
            movie.stdin.write(np.concatenate((a,spacer,b),axis=1).tobytes())
    finally:
        renderer.close()
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError("Could not encode the death comparison")
    print({"first":begin+1,"recovered_ready":pivot+1,"last":end},flush=True)


if __name__=="__main__":
    main()
