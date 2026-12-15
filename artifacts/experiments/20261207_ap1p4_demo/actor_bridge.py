"""Bridge brief display dropouts during continuous active play."""
from math import hypot

from artifacts.pacman_display.state import wrapped


class ActorBridge:
    """Two observations can support one short display track. Rendered positions never become observations."""

    def __init__(self, frames=1, motion=False):
        self.frames, self.motion = frames, motion
        self.reset()

    def reset(self):
        self.seen = [None] * 5
        self.motion_xy = [None] * 5
        self.ages = [0] * 5
        self.active = False

    def step(self, read):
        active = read["phase"] == 0 and not read["frightened"]
        if not active or not self.active:
            self.reset()
        self.active = active
        if not self.active:
            return read
        points = [read["pac"], *read["ghosts"]]
        result = points.copy()
        for i, raw in enumerate(points):
            prior, age = self.seen[i], self.ages[i]
            if raw is not None:
                delta = wrapped(prior, raw) if prior is not None and age == 0 else None
                self.motion_xy[i] = delta if delta is not None and hypot(*delta) <= 8 else None
                self.seen[i], self.ages[i] = raw, 0
            else:
                self.ages[i] += 1
                # Losing current position is different from choosing a turn. The bridge never consumes a key.
                if prior is not None and self.motion_xy[i] is not None and self.ages[i] <= self.frames:
                    dx, dy = self.motion_xy[i] if i and self.motion else (0., 0.)
                    result[i] = ((prior[0] - 32 + dx*(age+1)) % 224 + 32, prior[1] + dy*(age+1))
        return {**read, "pac": result[0], "ghosts": result[1:]}
