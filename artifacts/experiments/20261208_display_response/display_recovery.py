"""Bridge uncertain actor sightings downstream of the demo's gameplay decisions."""
from importlib import import_module

distance = import_module("artifacts.experiments.20261207_ap1p4_demo.player_track").distance


class Pose:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.missing = self.fade = 0
        self.shown = False

    def observe(self, point, returning=False):
        self.last = point
        self.shown = True
        self.missing = 0
        if returning:
            self.fade = 3
        opacity = {3:0.30, 2:0.58, 1:0.82}.get(self.fade, 1.)
        if self.fade:
            self.fade -= 1
        return point, opacity

    def recover_local(self, options):
        sources = options()
        if len(sources) < 2:
            return None
        first, second = [source.select(self.last,13,.004) for source in sources]
        if first[0] is not None and second[0] is not None and distance(first[0],second[0]) <= 7:
            return max((first,second), key=lambda candidate:candidate[1])[0]
        return None

    def step(self, point, options, opponents, hold):
        if self.last is None:
            return self.observe(point) if point is not None else (None, 1.)
        if point is None:
            if hold and self.missing < 3:
                nearby = self.recover_local(options)
                if nearby is not None:
                    return self.observe(nearby)
            return self.wait(options,hold)
        if distance(self.last,point) <= 16:
            return self.observe(point)
        if any(distance(p,point) <= 11 and distance(p,self.last) > 18 for p in opponents):
            return self.wait(options,hold)
        if self.shown:
            # The old pose may still be visible as a short hold.
            return self.wait(options,0)
        return self.observe(point,returning=True)

    def wait(self, options, hold):
        self.missing += 1
        self.fade = 0
        self.shown = False
        if self.last is None or self.missing > hold:
            return None, 1.
        if not any(source.probability.sum() >= .55 for source in options()):
            return None, 1.
        self.shown = True
        return self.last, (0.65 if self.missing == 1 else 0.40)


class Recovery:
    def __init__(self):
        self.actors = [Pose() for _ in range(5)]
        self.previous = None

    def reset(self):
        self.previous = None
        for actor in self.actors:
            actor.reset()

    def step(self, row, evidence):
        phase = row["phase"]
        previous, self.previous = self.previous, phase
        if phase != 0:
            if phase in (2,3,4) or (previous in (2,3,4) and phase == 1):
                for actor in self.actors:
                    actor.reset()
            else:
                for actor in self.actors:
                    actor.missing += int(actor.last is not None)
                    actor.shown = False
            return row

        scared = bool(row["frightened"])
        points = [row["pac"], *row["ghosts"]]
        output, opacity = [], []
        for i,(actor, point) in enumerate(zip(self.actors, points, strict=True)):
            opponents = [output[0]] if i and output[0] is not None else []
            q, alpha = actor.step(point, lambda:evidence()[i], opponents, hold=0 if i and scared else 2)
            output.append(q)
            opacity.append(alpha)
        return {**row, "pac":output[0], "ghosts":output[1:],
                "heading":row["heading"] if output[0] is points[0] else None, "bridge_alpha":opacity}
