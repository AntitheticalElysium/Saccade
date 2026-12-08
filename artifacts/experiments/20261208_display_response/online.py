"""Frozen, streaming presentation head for the qualified 5k display."""
from collections import deque
from pathlib import Path
import torch
from saccade import train as T
from .features import spatial_features
from .interaction import Interaction
from .phase import PhaseNet,WINDOW
from .native import EventNet
from .response import Presentation

TRACK_NAMES=("track","robust","dense_track","dense_robust")
MODE="response_onset_mix_middle_slew"


def bundle():
    from .samples import OUT,T as source
    def read(name):
        return torch.load(OUT/f"{name}.pt",weights_only=True,map_location="cpu")
    reader=source.PLAY.load_reader(source.READER)
    gru=read("dense_gru")
    if gru["world_sha256"]!=reader.world_sha256:
        raise ValueError("Phase and actor readers use different encoders")
    package=dict(world=reader.world_sha256,reader=reader.bundle_sha256,
                 phase_digest=T.file_sha256(source.SUP/"phase-reader.pt"),
                 gru=gru["weights"],interaction=[read(name) for name in TRACK_NAMES],
                 onset=read("onset"),sustain=read("events"))
    torch.save(package,OUT/"response.pt")


def restored(model,state):
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


class OnlineReader:
    def __init__(self,reader,phase_reader,weights):
        package=torch.load(weights,weights_only=True,map_location="cpu")
        if (package["reader"]!=reader.bundle_sha256 or package["world"]!=reader.world_sha256
                or package["phase_digest"]!=T.file_sha256(phase_reader)):
            raise ValueError("The response reader requires its matching world, phase and actor readers")
        self.reader=reader
        self.presentation=Presentation(reader,phase_reader,MODE)
        self.gru=restored(PhaseNet("gru"),package["gru"])
        self.pairs=[restored(Interaction(row["history"]),row["weights"]) for row in package["interaction"]]
        self.onset=[restored(EventNet(),w) for w in package["onset"]]
        self.sustain=[restored(EventNet(),w) for w in package["sustain"]]
        self.frames=deque(maxlen=WINDOW)
        self.history=deque(maxlen=6)
        self.risks=deque(maxlen=6)

    @torch.inference_mode()
    def reset(self,history=None):
        self.presentation.reset()
        self.frames.clear()
        self.history.clear()
        self.risks.clear()
        if history is not None:
            from .samples import T as source
            for frame in history:
                raw=self.reader.read(frame[None])[0]
                self.step(raw,frame,None,False,lambda:source.TRACK.actor_choices(self.reader,frame[None])[0])

    @torch.inference_mode()
    def observe(self,tokens,physical):
        frame=tokens.float()
        self.frames.append(frame)
        x=frame[None]
        pair,_=spatial_features(self.reader.player(x),self.reader.ghosts(x))
        self.history.append(pair[0])
        recent=torch.stack([self.history[0]]*(6-len(self.history))+list(self.history))[None]
        risk=torch.cat([net(recent).sigmoid() for net in self.pairs])
        self.risks.append(risk)
        window=torch.stack([self.frames[0]]*(WINDOW-len(self.frames))+list(self.frames))[None]
        gru=self.gru(window)[0].softmax(-1)
        if physical is None:
            return gru.numpy(),None
        raw=self.reader.heads.status(x.flatten(1))[0,:6].softmax(-1)
        hidden=self.presentation.life.hidden(physical.float()).softmax(-1)
        inputs=torch.cat([gru[1:3],raw[1:3],hidden[1:3],risk,torch.stack(list(self.risks)).amax(0)])
        event=torch.stack([net(inputs).sigmoid() for net in self.sustain]).mean()
        if self.presentation.life.phase==0:
            onset=torch.stack([net(inputs).sigmoid() for net in self.onset]).mean()
            event=(event+onset)/2
        return gru.numpy(),float(event)

    def step(self,row,tokens,physical,terminal,options):
        phase,event=self.observe(tokens,physical)
        return self.presentation.step(row,physical,terminal,options,phase,event)


if __name__=="__main__":
    bundle()
