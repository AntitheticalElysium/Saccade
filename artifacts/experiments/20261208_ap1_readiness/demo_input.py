"""Exercise manual stepping in the CUDA demo and match it to ordinary playback."""
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

SOURCE=import_module("artifacts.experiments.20261208_actor_continuity.tapes")
VIEW=SOURCE.VIEW
PLAY=VIEW.PLAY
OUT=Path(__file__).resolve().parent/"run"
KEYS=[2]+[1]*6


class Playback(PLAY.Loop):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.observations=[]
        self.deadline=perf_counter()+90
        self.stage=0

    def show(self,reply,started,input_time):
        super().show(reply,started,input_time)
        obs,fix,_=reply
        assert self.world.learned_look
        self.observations.append((obs.periphery.numpy(), tuple(fix), obs.reward, self.display.scene.pac))

    def headless(self,_keys):
        super().headless(KEYS)

    def poll(self):
        pg=PLAY.pg
        def press(key, mod=0):
            pg.event.post(pg.event.Event(pg.KEYDOWN,key=key,mod=mod))
        if perf_counter()>self.deadline:
            raise TimeoutError("The startup or step burst did not make progress")
        if self.world is not None and self.stage==0:
            press(pg.K_TAB)
            press(pg.K_LEFT)
            self.stage=1
        elif self.stage==1:
            assert not self.sent
            press(pg.K_PERIOD)
            self.stage=2
        elif self.stage==2 and self.tick==1:
            press(pg.K_UP)
            press(pg.K_PERIOD,pg.KMOD_SHIFT)
            self.stage=3
        elif self.stage==3 and self.tick==7:
            press(pg.K_ESCAPE)
            self.stage=4
        return super().poll()


def main():
    base=["viewer","--qualified-eye","--eye-share","1","--proposal-mode","constrained","--lifecycle","latent",
          "--identity-handoff","--track-actors","--gaze","--device","cuda","--paused","--checkpoint",str(SOURCE.CKPT),
          "--reader",str(SOURCE.READER),"--hidden-reader",str(SOURCE.SUP/"hidden-reader.pt"),
          "--phase-reader",str(SOURCE.SUP/"phase-reader.pt"),"--response-reader",
          str(SOURCE.EXP/"20261208_display_response/run/response.pt")]
    logs=[]
    class Registered(Playback):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            logs.append(self)
    for variant in ([],["--headless","7"]):
        with patch.object(PLAY,"Loop",Registered),patch.object(sys,"argv",base+variant):
            VIEW.main()
        assert logs[-1].sent==KEYS
        assert len(logs[-1].observations)==7
    for a,b in zip(logs[0].observations,logs[1].observations,strict=True):
        np.testing.assert_allclose(a[0],b[0],atol=2e-5,rtol=1e-5)
        assert a[1:]==b[1:],(a[1:],b[1:])
    rows=logs[0].observations
    result=dict(commands=KEYS,fixations=[r[1] for r in rows],player=[r[3] for r in rows],
                matches_ordinary_playback=True,timing=logs[0].timing())
    print(result,flush=True)
    (OUT/"step_mode.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
