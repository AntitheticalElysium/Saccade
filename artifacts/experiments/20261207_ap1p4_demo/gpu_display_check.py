"""Exercise the real demo's event loop with scripted local inputs and native CUDA generation."""
import argparse
import sys
from time import perf_counter
from unittest.mock import patch

from . import play


class ScriptedLoop(play.Loop):
    key_order=(play.pg.K_RIGHT,play.pg.K_UP,play.pg.K_LEFT,play.pg.K_DOWN)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.previous=None
        self.inputs=0
        self.next_input=0.
        self.started=perf_counter()

    def poll(self):
        pg=play.pg
        if self.world is not None and self.future is not None and not self.future.done():
            if self.tick>=8 and self.inputs==len(self.input_times) and self.inputs<12 and perf_counter()>=self.next_input:
                key=self.key_order[self.inputs%len(self.key_order)]
                if self.previous is not None:
                    pg.event.post(pg.event.Event(pg.KEYUP,key=self.previous))
                pg.event.post(pg.event.Event(pg.KEYDOWN,key=key))
                if self.inputs==2:
                    pg.event.post(pg.event.Event(pg.KEYDOWN,key=pg.K_g))
                self.previous=key
                self.inputs+=1
                self.next_input=perf_counter()+.35
        if (len(self.input_times)>=12 or (self.world is not None and self.world.terminal)
                or perf_counter()-self.started>60):
            pg.event.post(pg.event.Event(pg.QUIT))
        super().poll()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--reader",required=True)
    ap.add_argument("--timing",required=True)
    ap.add_argument("--published-eye",action="store_true")
    a, more=ap.parse_known_args()
    command=[sys.argv[0],"--checkpoint",a.checkpoint,"--reader",a.reader,"--timing",a.timing,"--device","cuda"]
    if a.published_eye:
        command.append("--published-eye")
    command.extend(more)
    with patch.object(play,"Loop",ScriptedLoop),patch.object(sys,"argv",command):
        play.main()


if __name__=="__main__":
    main()
