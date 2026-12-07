"""Causal, display-only actor association against the last presented poses."""
import numpy as np
from .tapes import TRACK


class Track:
    def __init__(self):
        self.last = self.proposal = None
        self.age = self.hits = self.hidden = 0

    def observe(self, point):
        self.last = point
        self.proposal = None
        self.age = self.hits = self.hidden = 0
        return point

    def step(self, point, get, frightened, mode):
        if self.last is None:
            return self.observe(point)
        distance = TRACK.distance(self.last, point) if point is not None else np.inf
        if distance <= 14:
            return self.observe(point)
        fused=mode.startswith("motion_joint")
        if not frightened:
            options = [a.select(self.last, 13, .012 if fused else .035) for a in get()]
            best,score = max(options, key=lambda r:r[1])
            if best is not None:
                return self.observe(best)
        self.age += 1
        if point is not None and self.proposal is not None and TRACK.distance(self.proposal, point) <= 14:
            self.hits += 1
        else:
            self.hits = int(point is not None)
        self.proposal = point
        if distance <= 30 and mode != "confirmed" and not frightened:
            delta = np.subtract(point,self.last)
            if abs(delta[0])>128 and abs(self.last[1]-140)<=6 and abs(point[1]-140)<=6:
                delta[0] = (delta[0]+128)%256-128
            pos = np.add(self.last,delta*(12/distance))
            if abs(pos[1]-140)<=6:
                pos[0] = (pos[0]-16)%256+16
            return self.observe(tuple(pos))
        if self.age <= (3 if fused else 2) and not frightened and not self.hidden:
            return self.last
        if fused and self.hidden and point is not None:
            if mode=="motion_joint_pair" and self.hidden>=2 and self.hits>=2:
                sources=get()
                if len(sources)>1 and all(o.select(point,10,.15)[0] is not None for o in sources):
                    return self.observe(point)
            if mode in ("motion_joint_safe","motion_joint_pair"):
                if (self.hits>=2 and self.hidden>=4) or self.hidden>=7:
                    return self.observe(point)
            elif self.hits>=2 or self.hidden>=3:
                return self.observe(point)
        regained = mode=="motion_fast" and (self.hidden>=6 or (self.hits>=3 and self.hidden>=2))
        if mode=="motion_balanced":
            regained = self.hidden>=6 and self.hits>=2
        if (self.hits >= 2 and self.hidden and distance <= 14+8*self.hidden) or (point is not None and regained):
            return self.observe(point)
        self.hidden += 1
        return None


class Continuity:
    def __init__(self,mode="bounded"):
        self.mode = mode
        self.actors = [Track() for _ in range(5)]
        self.previous = None
        self.frozen = None
        self.raw_points = None
        self.velocity = None

    def phase_evidence(self, row):
        points=[row["pac"],*row["ghosts"]]
        prior=self.raw_points
        self.raw_points=points
        if prior is None:
            return row
        vectors=np.array([np.subtract(b,a) if a is not None and b is not None else (0.,0.) for a,b in zip(prior,points)])
        old=self.velocity
        self.velocity=vectors
        if row["phase"]!=2 or self.previous!=0:
            return row
        if self.mode.startswith("motion_joint"):
            if old is None or np.sum(((old*vectors).sum(1)>6)&(np.linalg.norm(vectors,axis=1)<=13)&(np.linalg.norm(old,axis=1)<=13))<2:
                return row
            return {**row,"phase":0}
        movement=[TRACK.distance(a,b) for a,b in zip(prior,points) if a is not None and b is not None]
        if sum(2<=d<=13 for d in movement)>=2:
            return {**row,"phase":0}
        return row

    def step(self, row, evidence):
        phase = row["phase"]
        if phase in (3,4) or (phase==1 and self.previous==2):
            self.actors = [Track() for _ in range(5)]
        was = self.previous
        self.previous = phase
        if phase in (3,4):
            return row
        inputs = [row["pac"],*row["ghosts"]]
        if phase == 2:
            if was != 2:
                self.frozen = []
                for j,(p,track) in enumerate(zip(inputs,self.actors)):
                    if track.last is not None and track.hidden == 0 and (p is None or TRACK.distance(p,track.last)>14):
                        p = track.last
                    self.frozen.append(track.observe(p) if p is not None else None)
            points = self.frozen
        else:
            points = [track.step(item,lambda:evidence()[j],j and bool(row["frightened"]), self.mode)
                      for j,(item,track) in enumerate(zip(inputs,self.actors))]
        return {**row,"pac":points[0],"ghosts":points[1:],"heading":row["heading"] if points[0] is inputs[0] else None}
