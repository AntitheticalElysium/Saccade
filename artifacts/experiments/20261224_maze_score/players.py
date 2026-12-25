"""How much of the Memory Maze score is memory? One scripted driver, four amounts of memory, the official game (sizes, lengths, physics, rewards).
No model, no training. The players differ only in how long they remember what their own camera showed them:

    knows      the whole maze from the start (nobody can, it bounds the driver)
    all        everything it has seen since the start of the maze
    N          only what it saw in its last N steps; 0: the present view alone
    (all, N)   where every object it has seen is, but walls and open squares for N steps only (and the reverse)

Each heads for the object asked for if it remembers where it is, by the shortest path that isn't known to be blocked; if not, for the nearest
square whose middle, where objects stand, it doesn't remember having seen (0: for a square in view, drawn at random, farther ones likelier). It keeps a destination until it is
reached or seen. A square is seen when a followed pixel's ray (the judge's 729) lands on it.

    V=~/.cache/sims/memory-maze-venv/bin/python; $V players.py SIZE MAZES OUT.json [SEED]
"""
import json, sys, time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261223_maze_judge"))
import collect as C
import panel as P
from memory_maze import tasks

MAKE = {9: tasks.memory_maze_9x9, 11: tasks.memory_maze_11x11, 13: tasks.memory_maze_13x13, 15: tasks.memory_maze_15x15}
STEPS = {9: 1000, 11: 2000, 13: 3000, 15: 4000}                          # the benchmark's episode lengths
NEVER = -10 ** 9
STRAIGHT = 0.12                                                          # radians within which it goes straight on (one turning command: 0.31)
ROOM, SHARP = 0.22, 1.0                                                  # half the body's width, in squares; radians above which it turns on the spot


def way(blocked, start, goals):
    """Breadth first over the squares not known to be blocked: the path from start to the nearest goal (a boolean map)."""
    came, queue = {start: None}, deque([start])
    while queue:
        s = queue.popleft()
        if goals[s]:
            path = [s]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            return path[::-1]
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = s[0] + d[0], s[1] + d[1]
            if 0 <= n[0] < blocked.shape[0] and 0 <= n[1] < blocked.shape[1] and n not in came and not blocked[n]:
                came[n] = s
                queue.append(n)


class Player:
    reach = np.inf                                                       # metres within which seeing a square is enough to have searched it

    def __init__(self, z, memory):
        self.z, self.memory, shape = z, memory, z.layout.shape
        self.open, self.wall, self.searched = (np.full(shape, NEVER) for _ in range(3))                                 # when each was last seen
        self.there = np.full(len(z.targets), NEVER)
        self.squares = [self.square(z.d.geom_xpos[g, :2]) for g in z.geoms]
        self.rng, self.last, self.stuck, self.aim = np.random.default_rng(0), None, 0, None

    def square(self, xy):
        x, y = np.clip(self.z.place(np.asarray(xy)).astype(int), 0, np.array(self.z.layout.shape)[::-1] - 1)
        return int(y), int(x)

    def see(self, t, cam, rot):
        z = self.z
        x, geom, d = P.surface(z, cam, rot)
        hit = geom >= 0
        wall = hit & z.walls[np.maximum(geom, 0)]
        floor = hit & ~wall & (x[:, 2] < 0.05)
        at = z.place(x[:, :2])
        off = np.abs(at - at.round())                                     # a wall's face lies on a line between squares: the wall is the one across it
        face, flat = off.argmin(1), off.max(1) > 0.05                     # (a point in a corner belongs to neither)
        behind = np.floor(at)
        middle = np.linalg.norm(at - behind - 0.5, axis=1) < 0.29         # floor that an object there would cover (0.6 m, in squares of 2 m)
        n = np.arange(len(at))
        behind[n, face] = at.round()[n, face] - (d[n, face] < 0)
        for on, squares, to in ((floor, at, self.open), (floor & middle & (np.linalg.norm(x - cam, axis=1) < self.reach), at, self.searched), (wall & flat, behind, self.wall)):
            q = np.floor(squares[on]).astype(int)
            q = q[((q >= 0) & (q < np.array(z.layout.shape)[::-1])).all(1)]   # (the outer wall is outside the map)
            to[q[:, 1], q[:, 0]] = t
        for i, g in enumerate(z.geoms):
            if (geom == g).any():
                self.there[i] = t
        self.open[self.square(cam[:2])] = self.searched[self.square(cam[:2])] = t

    def act(self, t, cam, forward):
        z, here = self.z, self.square(cam[:2])
        if self.memory == "knows":
            blocked, goal = z.layout == 0, True
            unknown = np.zeros_like(blocked)
        else:
            things, since = (0 if n == "all" else t - n for n in (self.memory if isinstance(self.memory, tuple) else (self.memory,) * 2))
            seen_wall = (self.wall >= since) & (self.open < since)
            blocked, goal = seen_wall, self.there[z.goal] >= things
            unknown = ~seen_wall & (self.searched < since)
        blocked = blocked.copy()
        blocked[here] = False
        goals = np.zeros(z.layout.shape, bool)
        if goal:
            goals[self.squares[z.goal]], self.aim = True, None
        elif self.memory == 0:
            if self.aim is None or here == self.aim or blocked[self.aim]:
                seen = np.argwhere(self.open >= t)
                far = np.abs(seen - here).sum(1).astype(float)
                self.aim = tuple(seen[self.rng.choice(len(seen), p=far / far.sum())].tolist()) if far.sum() else None
            if self.aim is not None:
                goals[self.aim] = True
        elif self.aim is not None and unknown[self.aim] and here != self.aim:
            goals[self.aim] = True
        else:
            goals = unknown.copy()
            goals[here] = False
        path = way(blocked, here, goals)
        if path is None and self.aim is not None:
            self.aim = None
        elif path is not None and not goal:
            self.aim = path[-1]
        moved = self.last is None or np.linalg.norm(cam[:2] - self.last) > 0.02
        self.stuck, self.last = 0 if moved else self.stuck + 1, cam[:2].copy()
        self.lost = path is None or self.stuck > 12                       # nowhere left to go, or held by a corner: a random command
        if self.lost:
            return int(self.rng.integers(1, 6))
        at = z.place(cam[:2])
        ends = [np.array(s[::-1]) + 0.5 for s in path[1:]] or [at]
        if goal:
            ends[-1] = z.place(z.d.geom_xpos[z.geoms[z.goal], :2])
        to = ends[0]
        for e in ends[1:]:                                               # cut the corner: the farthest square of the path in a clear straight line
            side = np.array([-(e - at)[1], (e - at)[0]]) / max(np.linalg.norm(e - at), 1e-6) * ROOM
            line = (at + np.linspace(0, 1, 40)[:, None] * (e - at))[None] + np.array([[-1.], [0.], [1.]])[..., None] * side
            q = np.clip(line.reshape(-1, 2).astype(int), 0, np.array(blocked.shape)[::-1] - 1)
            if blocked[q[:, 1], q[:, 0]].any():
                break
            to = e
        want = to - at
        turn = np.arctan2(forward[0] * want[1] - forward[1] * want[0], forward @ want)
        if abs(turn) > SHARP:
            return 2 if turn > 0 else 3
        return 1 if abs(turn) < STRAIGHT else (4 if turn > 0 else 5)


def score(size, seed, memory, steps):
    z = C.Maze(MAKE[size], seed)
    z.kind = None
    for i in range(z.m.ngeom):
        if z.m.geom(i).name.startswith("walker/"):
            z.m.geom_group[i] = 5                                        # its own body never hides the view
    player, rewards = Player(z, memory), []
    for t in range(steps):
        cam, mat = z.pose()
        rot = mat.reshape(3, 3)
        if memory != "knows":
            player.see(t, cam, rot)
        rewards.append(z.step(player.act(t, cam, -rot[:2, 2]))[0])
    z.env.close()
    return rewards


if __name__ == "__main__":
    size, mazes, out, first = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0
    done = {}
    for memory in (("all", 64), ("all", 0), (64, "all")) if sys.argv[-1] == "split" else ("knows", "all", 256, 64, 0):
        tic, rows = time.monotonic(), []
        for k in range(first, first + mazes):
            r = np.array(score(size, 9_000_000 + k, memory, STEPS[size]))
            rows.append([float(r.sum()), *(float(q.sum()) for q in np.array_split(r, 4))])
        done[str(memory)] = rows
        s = np.array(rows)
        print(f"{size}x{size} memory {memory}: {s[:, 0].mean():.1f} ± {s[:, 0].std() / len(s) ** .5:.1f}; by quarter {s[:, 1:].mean(0).round(1).tolist()}  ({time.monotonic() - tic:.0f} s)", flush=True)
        Path(out).write_text(json.dumps(done))
