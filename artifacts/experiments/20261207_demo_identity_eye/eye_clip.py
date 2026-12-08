"""Show the actual uniform and deliberate crops used in two matched-input dreams."""
import importlib
from types import SimpleNamespace

import numpy as np
import torch

from .audit import RUN, STUDY, LIFE
from .identity import IdentityGuard

PLAY=STUDY.PLAY
VIDEO=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.deliver")
PELLETS=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.pellet_stability")


def main():
    torch.set_num_threads(1)
    reader=PLAY.load_reader(STUDY.DEMO.FULL_READER)
    sup=PLAY.Supplement(reader,STUDY.DEMO.OUT/"hidden-reader-480.pt")
    renderer=VIDEO.RENDER.Remake(1,0)
    movie=VIDEO.start_video(RUN/"deliberate-gaze.mp4",456,fps=6)
    clips=[]
    try:
        for mode,title in (("uniform","Uniform acquisition"),("deliberate","Learned score with dwell")):
            dots=PELLETS.PelletDisplay(reader,STUDY.DEMO.FULL_READER.with_name("pellet-qualified.pt"))
            d=PLAY.Display(reader,renderer,1,pellets=dots,supplement=sup,tracks=STUDY.TRACK.ActorTracks(),
                           lifecycle=LIFE.Lifecycle(supplement=True),identity=IdentityGuard(cautious=True))
            with np.load(RUN/f"actual-{mode}.npz") as source:
                tape={k:source[k] for k in ("periphery","physical","fixation","rewards","keys","initial")}
            d.reset(SimpleNamespace(score=0,initial_tokens=torch.from_numpy(tape["initial"])))
            frames=[]
            for t,cmd in enumerate(tape["keys"][:144]):
                d.fix=tuple(int(k) for k in tape["fixation"][t])
                d.render(torch.from_numpy(tape["periphery"][t]),float(tape["rewards"][t]),torch.from_numpy(tape["physical"][t]))
                frames.append(VIDEO.RENDER.compose(d.pixels(True),title,"Actual acquired crop",f"Sent {PLAY.COMMANDS[int(cmd)]}",False))
            clips.append(frames)
        divider=np.zeros((340,8,3),np.uint8)
        for a,b in zip(*clips,strict=True):
            movie.stdin.write(np.concatenate((a,divider,b),axis=1).tobytes())
    finally:
        renderer.close(); movie.stdin.close()
        if movie.wait():
            raise RuntimeError("Could not encode the acquired gaze comparison")


if __name__=="__main__":
    main()
