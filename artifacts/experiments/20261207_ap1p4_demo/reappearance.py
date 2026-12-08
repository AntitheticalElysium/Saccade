"""Mark distant returns as new observations in the viewer."""
from .player_track import distance


class Reappearance:
    opacity = (.36, .70, 1.)

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = [None] * 5
        self.missing = [0] * 5
        self.fade = [0] * 5

    def apply(self, displayed, scene):
        if displayed["phase"] != 0:
            self.reset()
            return scene
        visible = [displayed["pac"], *displayed["ghosts"]]
        for actor, point in enumerate(visible):
            previous = self.last[actor]
            if point is None:
                self.missing[actor] += 1
                self.fade[actor] = 0
                continue
            if previous is not None and self.missing[actor] and distance(previous, point) > 24:
                self.fade[actor] = len(self.opacity)-1
            self.last[actor] = point
            self.missing[actor] = 0
        if any(self.fade):
            scene["actor_alpha"] = [self.opacity[-1-remaining] for remaining in self.fade]
            self.fade = [max(0, remaining-1) for remaining in self.fade]
        return scene
