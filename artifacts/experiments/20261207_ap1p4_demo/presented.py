"""Last-mile association in display coordinates, downstream of the model and actor readers."""
import numpy as np

from .player_track import distance


class PresentedTrack:
    """Track a single displayed identity, including short occlusions."""

    def __init__(self):
        self.last = None
        self.proposal = None
        self.age = 0
        self.hits = 0
        self.hidden = 0

    def observe(self, point):
        self.last = point
        self.proposal = None
        self.age = self.hits = self.hidden = 0
        return point

    def partial_step(self, point, gap):
        # Ease a moderate correction over the next few observations. Never draw
        # an interpolated route between distant detections.
        delta = np.subtract(point, self.last)
        tunnel = abs(self.last[1]-140) <= 6 and abs(point[1]-140) <= 6
        if tunnel:
            delta[0] = (delta[0]+128)%256-128
        position = np.add(self.last, delta * (12/gap))
        if tunnel:
            position[0] = (position[0]-16)%256+16
        return tuple(position)

    def confirmed(self, point, gap, candidates):
        if not self.hidden or point is None:
            return False
        if self.hidden >= 7:
            return True
        if self.hits < 2:
            return False
        if gap <= 14 + 8*self.hidden or self.hidden >= 4:
            return True
        if self.hidden < 2:
            return False
        sources = candidates()
        return len(sources)>1 and all(o.select(point,10,.15)[0] is not None for o in sources)

    def step(self, point, candidates, unnamed, check_absence=False):
        if self.last is None:
            return self.observe(point)
        gap = distance(self.last,point) if point is not None else np.inf
        if gap <= 14:
            return self.observe(point)
        if not unnamed:
            sources = candidates()
            if (check_absence and point is None and sources
                    and all(source.probability.sum()<.1 for source in sources)):
                self.hidden += 1
                self.age += 1
                self.hits = 0
                self.proposal = None
                return None
            nearby = [source.select(self.last,13,.012) for source in sources]
            best, _ = max(nearby,key=lambda item:item[1],default=(None,0.))
            if best is not None:
                return self.observe(best)
            if gap <= 30:
                return self.observe(self.partial_step(point,gap))

        self.age += 1
        if point is not None and self.proposal is not None and distance(self.proposal,point) <= 14:
            self.hits += 1
        else:
            self.hits = int(point is not None)
        self.proposal = point
        # Once absent, never pop the held pose back onto the screen.
        if self.age <= 3 and not unnamed and not self.hidden:
            return self.last
        if self.confirmed(point,gap,candidates):
            return self.observe(point)
        self.hidden += 1
        return None


class DisplayContinuity:
    """Check the current actor evidence before and after phase and identity arbitration."""

    def __init__(self,check_absence=True):
        self.check_absence=check_absence
        self.reset()

    def reset(self):
        self.actors = [PresentedTrack() for _ in range(5)]
        self.previous = self.frozen = self.raw_points = self.velocity = None

    def phase_evidence(self, row):
        points = [row["pac"],*row["ghosts"]]
        prior, self.raw_points = self.raw_points, points
        if prior is None:
            return row
        velocities = np.array([np.subtract(b,a) if a is not None and b is not None else (0.,0.)
                               for a,b in zip(prior,points,strict=True)])
        old, self.velocity = self.velocity, velocities
        if row["phase"] != 2 or self.previous != 0 or old is None:
            return row
        # Two consecutive, aligned motions are evidence against freezing the whole scene.
        moving = (((old*velocities).sum(1)>6) & (np.linalg.norm(velocities,axis=1)<=13)
                  & (np.linalg.norm(old,axis=1)<=13))
        return {**row,"phase":0} if moving.sum()>=2 else row

    def step(self, row, evidence):
        was, self.previous = self.previous, row["phase"]
        if self.previous in (3,4) or (self.previous==1 and was==2):
            self.actors = [PresentedTrack() for _ in range(5)]
        if self.previous in (3,4):
            return row
        inputs = [row["pac"],*row["ghosts"]]
        if self.previous == 2:
            if was != 2:
                self.frozen = []
                for point,track in zip(inputs,self.actors,strict=True):
                    if track.last is not None and not track.hidden and (
                            point is None or distance(point,track.last)>14):
                        point = track.last
                    self.frozen.append(track.observe(point) if point is not None else None)
            points = self.frozen
        else:
            points = []
            for i,(point,track) in enumerate(zip(inputs,self.actors,strict=True)):
                unnamed = i>0 and bool(row["frightened"])
                points.append(track.step(point,lambda:evidence()[i],unnamed,self.check_absence))
        heading = row["heading"] if points[0] is inputs[0] else None
        return {**row,"pac":points[0],"ghosts":points[1:],"heading":heading}
