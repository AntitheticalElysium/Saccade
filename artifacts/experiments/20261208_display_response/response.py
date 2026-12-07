"""Causal presentation using temporal, interaction and native prediction cues."""
from collections import deque
from copy import deepcopy
from .policy import near, player_update, phase_decision
from .samples import T
from .cache import OLD


class Presentation:
    def __init__(self, reader, phase_reader, mode):
        self.life=OLD.LIFE.Lifecycle(True,phase_reader,reader)
        self.tracks=T.TRACK.ActorTracks()
        self.guard=OLD.ID.IdentityGuard(cautious=True)
        self.display=T.PLAY.DisplayContinuity()
        self.mode=mode
        self.contacts=deque(maxlen=2)
        from .smooth import GhostMotion
        self.motion=GhostMotion()

    def reset(self):
        self.life.reset()
        self.tracks.reset()
        self.guard.reset()
        self.display.reset()
        self.contacts.clear()
        self.motion.previous=[None]*4

    def step(self, raw, physical, terminal, options, gru, event):
        code, immediate=phase_decision(gru,event,self.life.phase,"delay" in self.mode,"strict" in self.mode)
        if "middle" in self.mode and self.life.phase==0 and event is not None and code==2 and event<.70:
            code,immediate=0,False
        possible=(self.life.phase==0 and code==2 and not terminal)
        # A proposed transition still has to show what caused it before the pose freezes.
        row={**raw,"phase":0 if possible else code}
        choice=self.tracks.step(row,options)
        if "ghost" in self.mode:
            from .tracking import associate
            choice=associate(row,choice,self.display,options)
        if "carry" in self.mode:
            from .tracking import restore
            choice=restore(row,choice,self.display,options)
        if "skip" in self.mode:
            choice={**choice,"pac":row["pac"],"heading":row["heading"]}
        else:
            choice=player_update(row,choice,self.display,options)
        if choice["pac"] is not row["pac"]:
            choice["heading"]=None
        if possible:
            preview=deepcopy(self.guard).apply(choice,options)
            proposed=deepcopy(self.display).step(preview,options)
            if near(proposed):
                choice={**proposed,"phase":2}
            elif any(self.contacts):
                prior=next(r for r in reversed(self.contacts) if r is not None)
                choice={**choice,**prior,"phase":2}
            else:
                immediate=False
        state=self.life.update(choice,physical,terminal,confirm_death=immediate)
        state=self.guard.apply(state,options)
        shown=self.display.step(state,options)
        if "slew" in self.mode:
            shown=self.motion.update(shown)
        if shown["phase"]==0:
            self.contacts.append(self.life.actors(shown) if near(shown) else None)
        else:
            self.contacts.clear()
        return shown
