"""Present the model's lifecycle evidence without running game rules."""
import importlib

import torch

PHASE=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.phase_rank")

ACTIVE, READY, DEATH, LEVEL_END, GAME_OVER, UNKNOWN=range(6)


class Lifecycle:
    """Keep a death animation coherent across isolated contradictory display reads."""

    def __init__(self, supplement=False, phase_reader=None, reader=None):
        self.hidden=None
        if supplement:
            self.hidden=(PHASE.PhaseRead(phase_reader, reader) if phase_reader else PHASE.PhaseRead()).net
        self.reset()

    def reset(self):
        self.phase=None
        self.phase_frames=0
        self.pending=None
        self.pending_count=0
        self.pending_actors=None
        self.frozen=None
        self.previous_actors=None
        self.lives=None
        self.pending_lives=None
        self.life_count=0
        self.unconfirmed_losses=0
        self.waiting_after_death=False

    @staticmethod
    def actors(read):
        return {k:read[k] for k in ("pac","heading","ghosts","frightened")}

    @torch.inference_mode()
    def phase_hint(self,raw,physical):
        if self.hidden is None or physical is None:
            return raw,False
        if raw!=DEATH and (self.phase!=DEATH or self.phase_frames<33):
            return raw,False
        h=self.hidden(physical.float()).softmax(-1)
        extra_life=self.lives is not None and self.lives>self.unconfirmed_losses
        if self.phase==DEATH and self.phase_frames>=33 and extra_life and h[READY]>=.90:
            return READY,False
        if raw==DEATH:
            return raw,bool(h[DEATH]>=.80)
        return raw,False

    def stabilize_lives(self,life):
        if self.lives is None:
            self.lives=life
        elif self.phase in (ACTIVE,READY):
            if life!=self.pending_lives:
                self.pending_lives=life
                self.life_count=1
            else:
                self.life_count+=1
            if self.life_count>=3:
                if life<self.lives:
                    paid=min(self.lives-life,self.unconfirmed_losses)
                    self.unconfirmed_losses-=paid
                self.lives=life
        else:
            self.pending_lives=None
            self.life_count=0
        return max(0,self.lives-self.unconfirmed_losses)

    def update(self,read,physical=None,terminal=False,*,confirm_death=False):
        requested,confirmed=self.phase_hint(read["phase"],physical)
        if requested==DEATH and confirm_death:
            confirmed=True
        if requested==GAME_OVER and not terminal:
            requested=self.phase if self.phase is not None else UNKNOWN
        if self.waiting_after_death and requested in (DEATH,UNKNOWN):
            # A trailing death read belongs to the same incident until play has resumed.
            requested=READY
            confirmed=False
        actors=self.actors(read)
        if terminal:
            target=GAME_OVER
        elif self.phase is None:
            target=requested
        elif requested==self.phase:
            self.pending=None
            self.pending_count=0
            target=self.phase
        else:
            if requested!=self.pending:
                self.pending=requested
                self.pending_count=1
                self.pending_actors=actors
            else:
                self.pending_count+=1
            target=requested if confirmed or self.pending_count>=2 else self.phase

        if target!=self.phase:
            if self.phase==DEATH and target==READY and self.lives is not None:
                # Extra lives are charged on the displayed restart. A later agreeing HUD read pays the debt.
                self.unconfirmed_losses+=1
                self.waiting_after_death=True
            elif target in (ACTIVE,LEVEL_END,GAME_OVER):
                self.waiting_after_death=False
            self.phase=target
            self.phase_frames=0
            self.frozen=None
            if self.phase==DEATH:
                # Anchor the animation at the first supported death frame, even after confirmation.
                self.frozen=dict(self.pending_actors or actors)
                if self.frozen["pac"] is None and self.previous_actors is not None:
                    for k in ("pac","heading"):
                        self.frozen[k]=self.previous_actors[k]
            self.pending=None
            self.pending_count=0
        else:
            self.phase_frames+=1

        if self.phase==ACTIVE and requested==ACTIVE and actors["pac"] is not None:
            self.previous_actors=actors

        state={**read,"phase":self.phase,"lives":self.stabilize_lives(read["lives"])}
        if self.frozen is not None:
            state.update(self.frozen)
        return state
