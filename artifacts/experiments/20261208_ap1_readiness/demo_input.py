"""Exercise manual stepping in the CUDA demo and match it to ordinary playback."""
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SOURCE=import_module("artifacts.experiments.20261208_actor_continuity.tapes")
VIEW=SOURCE.VIEW
PLAY=VIEW.PLAY
OUT=Path(__file__).resolve().parent/"run"
KEYS=[2,4]+[1]*6


class Playback(PLAY.Loop):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.observations=[]
        self.renders=[]
        self.deadline=perf_counter()+90
        self.stage=0

    def show(self,reply,started,input_time):
        super().show(reply,started,input_time)
        obs,fix,_=reply
        assert self.world.learned_look
        self.observations.append((obs.periphery.numpy(), tuple(fix), obs.reward, self.display.scene.pac))
        self.renders.append(self.display.pixels(self.gaze).copy())

    def headless(self,_keys):
        super().headless(KEYS)

    def poll(self):
        pg=PLAY.pg

        def tap(key):
            pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))
            pg.event.post(pg.event.Event(pg.KEYUP, key=key))

        if perf_counter()>self.deadline:
            raise TimeoutError("The startup or queued steps did not make progress")
        if self.world is not None and self.stage==0:
            tap(pg.K_TAB)
            tap(pg.K_LEFT)
            self.stage=1
        elif self.stage==1 and self.future is not None:
            tap(pg.K_RIGHT)
            self.stage=2
        elif 2 <= self.stage < len(KEYS) and self.tick == self.stage:
            tap(pg.K_UP)
            self.stage += 1
        elif self.stage == len(KEYS) and self.tick == len(KEYS):
            tap(pg.K_ESCAPE)
            self.stage += 1
        return super().poll()


def step_sheet(renders):
    panels = [(1, "Before Up"), (2, "One Up press"), (7, "Six Up presses")]
    frame = Image.new("RGB", (720, 334), "#111722")
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for column, (index, title) in enumerate(panels):
        x = column * 238 + 8
        draw.text((x, 10), title, font=font, fill="#edf2ff")
        frame.paste(Image.fromarray(renders[index]), (x, 35))
    frame.save(OUT / "direct_step_frames.png")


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
    for variant in ([],["--headless",str(len(KEYS))]):
        with patch.object(PLAY,"Loop",Registered),patch.object(sys,"argv",base+variant):
            VIEW.main()
        assert logs[-1].sent==KEYS
        assert len(logs[-1].observations)==len(KEYS)
    for a,b in zip(logs[0].observations,logs[1].observations,strict=True):
        np.testing.assert_allclose(a[0],b[0],atol=2e-5,rtol=1e-5)
        assert a[1:]==b[1:],(a[1:],b[1:])
    for a, b in zip(logs[0].renders, logs[1].renders, strict=True):
        np.testing.assert_array_equal(a, b)
    rows=logs[0].observations
    result=dict(commands=KEYS,fixations=[r[1] for r in rows],player=[r[3] for r in rows],
                matches_ordinary_playback=True, render_pixels_match=True, timing=logs[0].timing())
    print(result,flush=True)
    (OUT/"direct_step.json").write_text(json.dumps(result,indent=2))
    step_sheet(logs[0].renders)


if __name__=="__main__":
    main()
