"""Is the way there in Saccade's memory at the moments in which it doesn't take it? The teacher's own planner decides again at each step of the motor's games (`as it is`), but it is given
nothing except what Saccade has stored by then: 81 points a frame, with their places in the world (its store's own; no picture, no map, no rays of the teacher's).

    python in_memory.py dump SIZE                                              # the repository's Python: the points of its games, and of 48 recorded walks -> OUT/points-*.npz
    ~/.cache/sims/memory-maze-venv/bin/python in_memory.py read SIZE           # the simulator's Python, which has the teacher (nothing is simulated)

A second planner is given only the points of the present frame, beside the thing's place. Where the two disagree, remembering walls is what matters: with whom does the motor side?
Others remember the walls of the last 4, 16 or 64 frames: the shortest memory that finds the right command says how long ago the wall that decides was last seen.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path.home() / ".cache/saccade_runs/20261229_motor_diagnosis"
SIDE = np.array([0, 0, 1, -1, 1, -1, 0])
SPANS = ("all", 0, 4, 16, 64)                                            # frames for which a planner remembers walls


def dump(size):
    import importlib.util
    import torch
    from stuck import RUNS, own, recorded
    spec = importlib.util.spec_from_file_location("space", Path(__file__).resolve().parents[1] / "20261222_maze_3d/saccade/space.py")
    SP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SP)
    seen = [g["geometry"] for path in sorted(OUT.glob(f"as_it_is-{size}-*.pt"), key=lambda p: int(p.stem.split("-")[-1])) for g in torch.load(path, weights_only=False)]
    if seen:
        maps = np.load(OUT / f"maps-{size}.npz")
        save("games", size, own(size), seen, [(maps[f"{k}_layout"], maps[f"{k}_objects"]) for k in range(len(seen))])
    seen, maps = [], []
    for r in torch.load(RUNS / "20261224_maze_motor/first/recorded-dev.pt", weights_only=False):
        g, j = r["key"].split(":")[1:]
        with np.load(RUNS / f"20261223_maze_judge/raw/raw-{int(g):05d}.npz") as z:
            if len(z[f"{j}_layout"]) == size:
                cam, rot, depth = (z[f"{j}_{q}"][:len(r["goal"])].astype(np.float64) for q in ("cam", "rot", "depth"))
                seen.append(SP.camera(cam, rot.reshape(-1, 3, 3), depth.reshape(-1, 81), 32 / np.tan(np.radians(40)), 32., 7))
                maps.append((z[f"{j}_layout"], z[f"{j}_objects"]))
    save("walks", size, recorded(size), seen, maps)


def save(what, size, games, seen, maps):
    out = {}
    for k, (e, x, (L, objects)) in enumerate(zip(games, seen, maps, strict=True)):
        out |= {f"{k}_{q}": v for q, v in dict(points=x[:, 12:336].reshape(-1, 81, 4), eye=x[:, 336:339], layout=L, objects=objects, **{q: e[q] for q in ("y", "a", "known", "shown", "goal", "stuck", "yaw", "thing", "way")}).items()}
    np.savez(OUT / f"points-{what}-{size}.npz", **out)


def one(a):
    """-> per memory (SPANS) and step: the command that follows; -1 where the thing isn't known or is in view."""
    what, size, k = a
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
    import teacher as K
    g = np.load(OUT / f"points-{what}-{size}.npz")
    q, n = (lambda name: g[f"{k}_{name}"]), size
    objects = q("objects")
    paper = SimpleNamespace(layout=np.ones((n, n)), targets=range(len(objects)), geoms=np.arange(len(objects)), d=SimpleNamespace(geom_xpos=objects), place=lambda xy: np.asarray(xy) / 2 + n / 2, goal=0)
    player, out = K.Q.Player(paper, "all"), np.full((len(SPANS), len(q("a"))), -1)
    points, eye, yaw, known, shown, goal = (q(name) for name in ("points", "eye", "yaw", "known", "shown", "goal"))
    for t in range(out.shape[1]):
        x, far = points[t, :, :3], points[t, :, 3]
        at, ray, hit = paper.place(x[:, :2]), x - eye[t], far < 99.                                          # (farther: the sky)
        off = np.abs(at - at.round())
        face, line = off.argmin(1), off.min(1) < 0.01                                                         # a wall's face lies on a line between two squares (a ball's skin doesn't)
        floor, wall = hit & (x[:, 2] < 0.05) & ~line, hit & (x[:, 2] >= 0.05) & line & (off.max(1) > 0.05)    # (low points on a line could be either: left out)
        i, behind = np.arange(81), np.floor(at)
        behind[i, face] = at.round()[i, face] - (ray[i, face] < 0)
        for on, squares, to in ((floor, at, player.open), (wall, behind, player.wall)):
            s = np.floor(squares[on]).astype(int)
            s = s[((s >= 0) & (s < n)).all(1)]
            to[s[:, 1], s[:, 0]] = t
        player.open[player.square(eye[t, :2])] = t
        if known[t] and not shown[t]:
            paper.goal, player.there[goal[t]] = goal[t], t
            for i, span in enumerate(SPANS):
                player.memory, player.aim, player.stuck, player.last = "all" if span == "all" else ("all", span), None, 0, None
                out[i, t] = player.act(t, eye[t], np.array([np.cos(yaw[t]), np.sin(yaw[t])]))
    true = q("layout") == 0
    return out, int(((player.wall >= 0) & (player.open < 0) & ~true).sum()), int(((player.wall >= 0) & (player.open < 0) & true).sum())


def read(size):
    for what, title in (("walks", "Recorded walks"), ("games", "Its own games")):
        if not (OUT / f"points-{what}-{size}.npz").exists():
            continue
        g = np.load(OUT / f"points-{what}-{size}.npz")
        K = sum(q.endswith("_yaw") for q in g.files)
        with Pool(4) as pool:
            rows = pool.map(one, [(what, size, k) for k in range(K)])
        cat = lambda name: np.concatenate([g[f"{k}_{name}"][:len(g[f"{k}_a"])] for k in range(K)])
        plans, y, a, on = np.concatenate([r[0] for r in rows], 1), cat("y"), cat("a"), cat("stuck")
        p, f = plans[:2]
        turned, ok = np.abs(np.degrees((cat("way") - cat("thing") + np.pi) % (2 * np.pi) - np.pi)), (p >= 0) & (y < 6)
        print(f"\n{title}, {size}x{size}: {K}. Squares that the stored points make walls: {sum(r[2] for r in rows)} rightly, {sum(r[1] for r in rows)} wrongly\n"
              f"{'The thing is known and out of view. Same command as the teacher:':70s}{'from all that is stored':>26s}{'from the present frame':>26s}{'the motor':>14s}")
        for name, q in (("all such moments", ok), ("  the way starts under 60 degrees from the thing's direction", ok & (turned < 60)), ("  the way starts 60 degrees or more from it", ok & (turned >= 60)), ("  stuck on the spot", ok & on)):
            if q.any():
                print(f"{name:70s}" + "".join(f"{100 * (x == y)[q].mean():{w}.0f}%" for x, w in ((p, 25), (f, 25), (a, 13))) + f"   {q.sum()} moments")
        q, side = ok & (p != f) & (p == y), SIDE[p] * SIDE[f] < 0
        print(f"Remembering walls changes the right command in {100 * q.sum() / ok.sum():.0f}% of these moments. There the motor does as the one that remembers in {100 * (a == p)[q].mean():.0f}%, as the one that forgets in "
              f"{100 * (a == f)[q].mean():.0f}%, neither in {100 * ((a != p) & (a != f))[q].mean():.0f}%")
        b = q & side & (SIDE[a] != 0)
        print(f"   and where the two turn to opposite sides, the motor turns to the side of the one that remembers in {100 * (SIDE[a] == SIDE[p])[b].mean():.0f}% ({b.sum()} moments)")
        found = np.select([plans[2] == p, plans[3] == p, plans[4] == p], [0, 1, 2], 3)                       # the shortest memory with the right command
        for i, name in enumerate(("in the last 4 frames", "5 to 16 frames ago", "17 to 64 frames ago", "longer ago")):
            m, n = q & (found == i), b & (found == i)
            if n.sum() > 30:
                print(f"      the wall that decides was last seen {name:22s} the motor is right in {100 * (a == p)[m].mean():.0f}% ({m.sum()} moments); left or right: {100 * (SIDE[a] == SIDE[p])[n].mean():.0f}% ({n.sum()})")


if __name__ == "__main__":
    dict(dump=dump, read=read)[sys.argv[1]](int(sys.argv[2]))
