"""Is the way there in Saccade's memory at the moments in which the motor doesn't take it? The teacher's own planner decides again at each step of recorded walks and of the motor's games
(`as it is`), but it is given nothing except what Saccade has stored by then: 81 points a frame, with their places in the world (its store's own; no picture, no map, no rays of the teacher's).

    python in_memory.py dump SIZE                                              # the repository's Python: those points, beside the motor's answers -> OUT/points-*.npz
    ~/.cache/sims/memory-maze-venv/bin/python in_memory.py read SIZE           # the simulator's Python, which has the teacher (nothing is simulated)
                                                      ... drawn SIZE           # could a lesson be answered from what it shows: 5,120 of the memories, drawn at random?
                                                      ... eight SIZE           # how many lessons hinge on a wall the motor no longer sees, for one command and for eight?
                                                      ... first SIZE           # is it worse in its own games than on recorded walks, the first time it stands somewhere?
    MOTOR=NAME ...                                                             # another motor's: OUT/NAME (steer.py)

Other planners are given the points of the present frame alone, or of the last 4, 16 or 64. Where they disagree with the first, remembering walls is what matters: with whom does the motor side?
The shortest memory that finds the right command says how long ago the wall that decides was last seen.
"""
import os, sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path.home() / ".cache/saccade_runs/20261229_motor_diagnosis"
GAMES = OUT / os.environ.get("MOTOR", "")
SIDE = np.array([0, 0, 1, -1, 1, -1, 0])                                 # commands: none, forward, left, right, forward + left, forward + right; 6: no lesson
SPANS = ("all", 0, 4, 16, 64)                                            # frames for which a planner remembers walls (0: those in view)
AGES = ("in the last 4 frames", "5 to 16 frames ago", "17 to 64 frames ago", "longer ago")
MOVES = np.array([[0.04, 0], [0.5, 0], [0.03, 0.32], [0.03, -0.32], [0.38, 0.32], [0.38, -0.32]])            # metres ahead and radians to the left per command (medians over 96 recorded walks)


# ---- the points

def dump(size):
    import importlib.util
    import torch
    from stuck import ANSWERS, RUNS, geometry, own, recorded
    spec = importlib.util.spec_from_file_location("space", HERE.parent / "20261222_maze_3d/saccade/space.py")
    SP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SP)

    def walk(key, T):
        g, j = key.split(":")[1:]
        with np.load(RUNS / f"20261223_maze_judge/raw/raw-{int(g):05d}.npz") as z:
            L, objects, cam, rot, depth = (z[f"{j}_{q}"] for q in ("layout", "objects", "cam", "rot", "depth"))
        rot = rot.reshape(-1, 3, 3).astype(np.float64)
        return L, objects, cam, rot, SP.camera(cam[:T].astype(np.float64), rot[:T], depth[:T].reshape(T, 81).astype(np.float64), 32 / np.tan(np.radians(40)), 32., 7) if len(L) == size else None

    seen = [g["geometry"] for path in sorted(GAMES.glob(f"as_it_is-{size}-*.pt"), key=lambda p: int(p.stem.split("-")[-1])) for g in torch.load(path, weights_only=False)]
    if seen:
        maps = np.load(OUT / f"maps-{size}.npz")
        save("games", size, own(size), seen, [(maps[f"{k}_layout"], maps[f"{k}_objects"]) for k in range(len(seen))])
    walks = [walk(r["key"], len(r["goal"])) for r in torch.load(ANSWERS, weights_only=False)]
    save("walks", size, recorded(size), [w[4] for w in walks if w[4] is not None], [w[:2] for w in walks if w[4] is not None])
    if size == 15 and GAMES == OUT:                                      # the motor of 26 December, which only watched and asks as AW1.6's will: its exam (goals.npz: what it was asked)
        facts, asked = torch.load(RUNS / "20261224_maze_motor/facts.pt", weights_only=False), np.load(OUT / "goals-26.npz")
        z = np.load(RUNS / "20261225_grown_together/maze-04-motor.npz")
        rows, n, T, k, games, seen, maps = z["rows"], len(z["names"]), 1000, np.arange(1000), [], [], []
        for i in np.unique(rows[:, 0].astype(int)):
            q, key, goal = rows[rows[:, 0] == i], str(asked[f"{i}_key"]), asked[f"{i}_goal"][:T].astype(int)
            L, objects, cam, rot, x = walk(key, T)
            f, at, a = facts[key], q[:, 1].astype(int), np.full(T, 6)
            a[at] = q[:, 4 + n].astype(int)
            y = np.where(np.isin(k, at), f["teach"].numpy()[k, goal].astype(int), 6)
            games.append(geometry(dict(a=a, y=y, known=f["noticed"].numpy()[k, goal] > 0, shown=f["shown"].numpy()[k, goal] > 0, goal=goal, xy=cam[:T + 1, :2],
                                       yaw=np.unwrap(np.arctan2(-rot[:, 1, 2], -rot[:, 0, 2]))[:T + 1]), L, objects))
            games[-1]["stuck"][:] = False                                # (it isn't its own body)
            seen.append(x), maps.append((L, objects))
        save("watched", size, games, seen, maps)


def save(what, size, games, seen, maps):
    out = {}
    for k, (e, x, (L, objects)) in enumerate(zip(games, seen, maps, strict=True)):
        out |= {f"{k}_{q}": v for q, v in dict(points=x[:, 12:336].reshape(-1, 81, 4), eye=x[:, 336:339], layout=L, objects=objects, **{q: e[q] for q in ("y", "a", "known", "shown", "goal", "stuck", "yaw", "thing", "way")}).items()}
    np.savez(GAMES / f"points-{what}-{size}.npz", **out)


# ---- the planners

class Walk:
    """One walk, and the teacher's planner reading what Saccade has stored of it."""

    def __init__(self, what, size, k):
        sys.path.insert(0, str(HERE.parent / "20261224_maze_teacher"))
        import teacher as K
        with np.load(GAMES / f"points-{what}-{size}.npz") as g:
            q = {name: g[f"{k}_{name}"] for name in ("points", "eye", "yaw", "known", "shown", "goal", "objects", "a")}
        self.never, self.T, n, objects = K.Q.NEVER, len(q["a"]), size, q["objects"]
        paper = SimpleNamespace(layout=np.ones((n, n)), targets=range(len(objects)), geoms=np.arange(len(objects)), d=SimpleNamespace(geom_xpos=objects), place=lambda xy: np.asarray(xy) / 2 + n / 2, goal=0)
        self.paper, self.player, self.eye, self.yaw, self.goal = paper, K.Q.Player(paper, "all"), q["eye"], q["yaw"], q["goal"]
        self.asks = q["known"][:self.T] & ~q["shown"][:self.T]           # the thing is known, and out of view
        x, far = q["points"][:self.T, :, :3], q["points"][:self.T, :, 3]
        at, hit = paper.place(x[..., :2]), far < 99.                     # (farther: the sky)
        off = np.abs(at - at.round())
        face, line = off.argmin(-1), off.min(-1) < 0.01                  # a wall's face lies on a line between two squares (a ball's skin doesn't)
        floor, wall = hit & (x[..., 2] < 0.05) & ~line, hit & (x[..., 2] >= 0.05) & line & (off.max(-1) > 0.05)              # (low points on a line could be either: left out)
        behind, (i, j) = np.floor(at), np.indices(face.shape)
        behind[i, j, face] = at.round()[i, j, face] - ((x - q["eye"][:self.T, None])[i, j, face] < 0)
        s = np.where(wall[..., None], behind, np.floor(at)).astype(int)
        inside = ((s >= 0) & (s < n)).all(-1)
        self.square, self.kind = s[..., 1] * n + s[..., 0], np.where(inside & floor, 1, np.where(inside & wall, 2, 0))       # per stored point: its square; floor, wall or neither

    def learn(self, frame, cells=slice(None), when=None):
        """The points of a frame (or any points, by frame and cell) enter the planner's map as seen at `when`."""
        s, kind, when = self.square[frame, cells], self.kind[frame, cells], frame if when is None else when
        for to, w in ((self.player.open, 1), (self.player.wall, 2)):
            to.reshape(-1)[s[kind == w]] = when

    def forget(self):
        self.player.open[:], self.player.wall[:] = self.never, self.never

    def plan(self, t, span="all", eye=None, yaw=None):
        """The command that follows at frame t from walls seen in its last `span` frames, for a body standing at `eye`."""
        player, eye, yaw = self.player, self.eye[t] if eye is None else eye, self.yaw[t] if yaw is None else yaw
        player.open[player.square(eye[:2])], player.there[:] = t, self.never
        self.paper.goal, player.there[self.goal[t]] = self.goal[t], t
        player.memory, player.aim, player.stuck, player.last = "all" if span == "all" else ("all", span), None, 0, None
        return player.act(t, eye, np.array([np.cos(yaw), np.sin(yaw)]))


def spans(a):
    """-> per memory (SPANS) and step: the command that follows; -1 where the thing isn't known or is in view."""
    w = Walk(*a)
    out = np.full((len(SPANS), w.T), -1)
    for t in range(w.T):
        w.learn(t)
        if w.asks[t]:
            out[:, t] = [w.plan(t, s) for s in SPANS]
    return out


def lessons(a, draw=5120, near=4):
    """The same, from what a lesson shows: `draw` of all the stored points, drawn with replacement, and the last few frames."""
    w, dice = Walk(*a), np.random.default_rng(a[1:])
    out = np.full(w.T, -1)
    for t in np.flatnonzero(w.asks):
        r = (dice.random(draw) * t * 81).astype(int)
        w.forget(), w.learn(r // 81, r % 81, when=t)
        for i in range(max(0, t - near), t + 1):
            w.learn(i, when=t)
        out[t] = w.plan(t)
    return out


def ahead(a, steps=8):
    """The next eight commands, planned at each step with what is known then: with every wall seen, and with those of the last 4 frames."""
    w = Walk(*a)
    out, n = np.full((2, w.T, steps), -1), len(w.player.wall)
    for t in range(w.T):
        w.learn(t)
        for m, span in enumerate(("all", 4) if w.asks[t] else ()):
            eye, yaw = w.eye[t].astype(float).copy(), float(w.yaw[t])
            for s in range(steps):
                c = out[m, t, s] = w.plan(t, span, eye, yaw)
                to = eye[:2] + MOVES[c, 0] * np.array([np.cos(yaw), np.sin(yaw)])
                x, y = np.clip(w.paper.place(to).astype(int), 0, n - 1)
                if w.player.wall[y, x] < 0 or w.player.open[y, x] >= 0:
                    eye[:2] = to
                yaw += MOVES[c, 1]
    return out


# ---- the readings

def over(f, what, size):
    """f over the walks of a set -> its answers, end to end; and what is known of each step."""
    g = np.load(GAMES / f"points-{what}-{size}.npz")
    K = sum(q.endswith("_yaw") for q in g.files)
    with Pool(4) as pool:
        out = pool.map(f, [(what, size, k) for k in range(K)])
    cat = lambda name: np.concatenate([g[f"{k}_{name}"][:len(g[f"{k}_a"])] for k in range(K)])
    turn = np.concatenate([np.r_[0, np.diff(g[f"{k}_yaw"])][:len(g[f"{k}_a"])] for k in range(K)])                          # what the body was doing
    return K, out, SimpleNamespace(y=cat("y"), a=cat("a"), stuck=cat("stuck"), turn=turn, off=np.abs(np.degrees((cat("way") - cat("thing") + np.pi) % (2 * np.pi) - np.pi)))


def read(size):
    for what, title in (("walks", "December's motor, recorded walks"), ("games", "December's motor, its own games"), ("watched", "The motor of 26 December, which only watched, recorded walks")):
        if not (GAMES / f"points-{what}-{size}.npz").exists():
            continue
        K, out, d = over(spans, what, size)
        plans, y, a = np.concatenate(out, 1), d.y, d.a
        p, f = plans[:2]
        ok = (p >= 0) & (y < 6)
        print(f"\n{title}, {size}x{size} ({K})\n{'The thing is known and out of view. Same command as the teacher:':70s}{'from all that is stored':>26s}{'from the present frame':>26s}{'the motor':>14s}")
        for name, q in (("all such moments", ok), ("  the way starts under 60 degrees from the thing's direction", ok & (d.off < 60)), ("  the way starts 60 degrees or more from it", ok & (d.off >= 60)), ("  stuck on the spot", ok & d.stuck)):
            if q.any():
                print(f"{name:70s}" + "".join(f"{100 * (x == y)[q].mean():{w}.0f}%" for x, w in ((p, 25), (f, 25), (a, 13))) + f"   {q.sum()} moments")
        q = ok & (p != f) & (p == y)
        b = q & (SIDE[p] * SIDE[f] < 0) & (SIDE[a] != 0)
        right, same = SIDE[a] == SIDE[p], np.where(np.abs(d.turn) < 0.05, 0, np.sign(d.turn) * SIDE[p])
        print(f"Remembering walls changes the right command in {100 * q.sum() / ok.sum():.0f}% of these moments. There the motor does as the planner that remembers in {100 * (a == p)[q].mean():.0f}%, as the one that forgets in "
              f"{100 * (a == f)[q].mean():.0f}%. Left or right: the right side in {100 * right[b].mean():.0f}% ({b.sum()})")
        found = np.select([plans[2] == p, plans[3] == p, plans[4] == p], [0, 1, 2], 3)
        for i, name in enumerate(AGES):
            m = b & (found == i)
            print(f"   the wall that decides was last seen {name:22s} the right side in {100 * right[m].mean():.0f}% ({m.sum()}); with the body turning to that side, still, or to the other: "
                  + ", ".join(f"{100 * right[m & (same == s)].mean():.0f}%" if (m & (same == s)).any() else "-" for s in (1, 0, -1)))


def drawn(size):
    _, out, d = over(spans, "walks", size)
    p, f = np.concatenate(out, 1)[:2]
    l, y = np.concatenate(over(lessons, "walks", size)[1]), d.y
    ok = (p >= 0) & (y < 6)
    for name, q in (("the thing is known and out of view", ok), ("where remembering walls changes the command", ok & (p != f) & (p == y))):
        print(f"{size}x{size}, {name}: like the teacher from all that is stored {100 * (p == y)[q].mean():.0f}%, from what a lesson shows {100 * (l == y)[q].mean():.0f}%, the motor {100 * (d.a == y)[q].mean():.0f}%")


def eight(size):
    A, B = np.concatenate(over(ahead, "walks", size)[1], 1)
    on = A[:, 0] >= 0
    d = (A != B)[on]
    print(f"{size}x{size}: {on.sum()} lessons, the thing known and out of view. A wall older than 4 frames changes the next command in {100 * d[:, 0].mean():.0f}%, one of the next eight in {100 * d.any(1).mean():.0f}% "
          f"(the 2nd {100 * d[:, 1].mean():.0f}%, the 4th {100 * d[:, 3].mean():.0f}%, the 8th {100 * d[:, 7].mean():.0f}%)")


def first(size, bins=(0, 30, 60, 90, 120, 181)):
    """Left or right where remembered walls decide, once per square and request: the first such moment of its first stay there (a trap is visited often because it is a trap). Recorded walks
    are weighed to the same angles between the way and the thing's direction."""
    sets = []
    for what in ("walks", "games"):
        K, out, d = over(spans, what, size)
        g, rows, at = np.load(GAMES / f"points-{what}-{size}.npz"), [], 0
        for k, plans in enumerate(out):
            T = plans.shape[1]
            (p, f), a, y, off = plans[:2], d.a[at:at + T], d.y[at:at + T], d.off[at:at + T]
            square, ask, seen, at = (g[f"{k}_eye"][:T, :2] / 2 + size / 2).astype(int), np.r_[0, np.cumsum(np.diff(g[f"{k}_goal"][:T].astype(int)) != 0)], {}, at + T
            for t, place in enumerate(zip(ask.tolist(), *square.T.tolist())):
                new, last = place not in seen, seen.get(place)
                if new or last == (t - 1, True):                         # still in its first stay, and nothing counted yet
                    count = p[t] >= 0 and y[t] < 6 and p[t] == y[t] and SIDE[p[t]] * SIDE[f[t]] < 0 and SIDE[a[t]] != 0
                    if count:
                        rows.append((k, SIDE[a[t]] == SIDE[p[t]], off[t]))
                    seen[place] = (t, not count)
        sets.append(np.array(rows, float))

    def alike(w, g):
        part = [((x[:, 2:] >= a) & (x[:, 2:] < b))[:, 0] for a, b in zip(bins, bins[1:]) for x in (w, g)]
        return sum(j.mean() * w[i, 1].mean() for i, j in zip(part[::2], part[1::2]) if i.any())
    W, G = sets
    dice, some = np.random.default_rng(0), lambda x: np.concatenate([x[x[:, 0] == k] for k in dice.choice(np.unique(x[:, 0]), len(np.unique(x[:, 0])))])
    gap = [g[:, 1].mean() - alike(w, g) for w, g in ((some(W), some(G)) for _ in range(3000))]
    print(f"{size}x{size}, the first time in a square for this request, where remembered walls decide between left and right: the right side in {100 * G[:, 1].mean():.0f}% of its own games' moments ({len(G)}), "
          f"in {100 * alike(W, G):.0f}% on recorded walks with the same angles ({len(W)}): {100 * (G[:, 1].mean() - alike(W, G)):+.0f} points {np.percentile(100 * np.array(gap), [2.5, 97.5]).round().astype(int).tolist()}")


if __name__ == "__main__":
    dict(dump=dump, read=read, drawn=drawn, eight=eight, first=first)[sys.argv[1]](int(sys.argv[2]))
