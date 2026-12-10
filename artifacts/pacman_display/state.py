"""From what the readers find in each dreamed frame to the state the remake's renderer draws (remake.js)."""

import math

SIZE = 288
GRID = 9
PHASES = ("Active", "Standby", "Disrupted", "Transition", "Ended", "Unknown")   # the collector's stateCode
PAD = 32                    # the 224 px arcade screen sits 32 px into the 288 px observation
K = 6                       # game updates per frame (artifacts/pacman_v2/manifest.json)
UP, LEFT, DOWN, RIGHT = range(4)                                       # the remake's dirEnum


def heading(dx, dy):
    if math.hypot(dx, dy) < .5:
        return None
    return (RIGHT if dx > 0 else LEFT) if abs(dx) >= abs(dy) else (DOWN if dy > 0 else UP)


def wrapped(a, b):
    """b - a in screen pixels, through the tunnel (the maze is 224 px wide)."""
    return (b[0] - a[0] + 112) % 224 - 112, b[1] - a[1]


class Scene:
    """One reading per dreamed frame -> one renderer state. A sprite's box centre (the readers' labels) is its actor
    pixel in the remake to within half a pixel (measured on the remake's own renders), so positions only lose the
    32 px pad. What a single frame can't give carries over: Pac-Man's facing when the heading head abstains, his
    mouth (the remake's: one step per pixel moved), the ghosts' facing (their displacement), the legs and the phase
    scripts' clocks (K updates per frame), the level (a finished level is followed by the next), and the score (each
    sampled reward once). The high score is this session's best."""

    def __init__(self, level, score, high=0):
        self.level, self.score, self.high = level, int(score), max(int(high), int(score))
        self.tick = self.steps = self.since = 0
        self.dir, self.pac, self.phase = LEFT, None, None
        self.ghosts, self.ghost_dir = [None] * 4, [LEFT] * 4

    def step(self, r, reward=0):
        self.tick += 1
        self.score += round(reward)
        self.high = max(self.high, self.score)
        if r["phase"] == 1 and self.phase == 3:
            self.level += 1
        self.since = self.since + K if r["phase"] == self.phase else 0
        self.phase = r["phase"]
        pac = None if r["pac"] is None else (round(r["pac"][0] - PAD), round(r["pac"][1]))
        if pac is not None and self.pac is not None:
            dx, dy = wrapped(self.pac, pac)
            self.steps += round(math.hypot(dx, dy))
            moved = heading(dx, dy)
            self.dir = r["heading"] if r["heading"] is not None else moved if moved is not None else self.dir
        elif r["heading"] is not None:
            self.dir = r["heading"]
        self.pac = pac if pac is not None else self.pac
        ghosts = []
        for k, g in enumerate(r["ghosts"]):
            g = None if g is None else (round(g[0] - PAD), round(g[1] + .5))
            if g is not None and self.ghosts[k] is not None:
                moved = heading(*wrapped(self.ghosts[k], g))
                self.ghost_dir[k] = self.ghost_dir[k] if moved is None else moved
            self.ghosts[k] = g
            ghosts.append(None if g is None else [*g, self.ghost_dir[k]])
        return dict(phase=self.phase, t=self.since, level=self.level, lives=r["lives"], score=self.score, high=self.high,
                    pellets="".join("1" if v else "0" for v in r["pellets"]),
                    pac=None if pac is None and self.phase != 2 else list(self.pac) if self.pac else None,
                    dir=self.dir, steps=self.steps, ghosts=ghosts, frames=self.tick * K,
                    frightened=[[round(x - PAD), round(y + .5), LEFT] for x, y in r["frightened"]],
                    fruit=None if r["fruit"] is None else [round(r["fruit"][0] - PAD), round(r["fruit"][1])])
