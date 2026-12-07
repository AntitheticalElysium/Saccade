"""Resolve contested actor identities across display gaps and lifecycle boundaries."""
import importlib

import numpy as np

TRACK = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.player_track")


class IdentityGuard:
    """Cross-check a distant reacquisition when it lands on a named ghost."""

    def __init__(self, margin=.12, cautious=False):
        self.margin=margin
        self.cautious=cautious
        self.reset()

    def reset(self):
        self.anchor=None
        self.time=0
        self.status="direct"

    def apply(self, read, evidence, fine=None):
        phase=read["phase"]
        point=read["pac"]
        self.status="direct"
        if phase!=0:
            # A visual death or READY label alone cannot establish a new actor location.
            self.time+=1
            return read
        if point is None:
            self.time+=1
            return read
        foes=[q for q in read["ghosts"] if q is not None]
        disputed=(self.anchor is not None and TRACK.distance(self.anchor,point)>18
                  and any(TRACK.distance(point,g)<=10 for g in foes))
        if disputed:
            if callable(fine):
                fine=fine()
            candidates=evidence()[0]
            # The projected and preprojection heads must both support a distant coincident position.
            support=[a.select(point,9,self.margin)[0] is not None for a in candidates]
            corroborated=(fine is not None and fine.supports(point)) if self.cautious else len(support)>=2 and all(support)
            if not corroborated:
                reach=14+7*min(self.time,2)
                local=[a.select(self.anchor,reach,.06) for a in candidates]
                if self.cautious:
                    local=[(p,q) for p,q in local if p is not None and not any(TRACK.distance(p,g)<=10 for g in foes)]
                if fine is not None:
                    local.extend(fine.local(self.anchor,reach,foes))
                nearby,confidence=max(local,key=lambda row:row[1],default=(None,0.))
                self.status="local" if nearby is not None else "withheld"
                point=nearby
        if point is not None:
            self.anchor=point
            self.time=0
        else:
            self.time+=1
        return {**read,"pac":point,"heading":read["heading"] if self.status=="direct" else None}
