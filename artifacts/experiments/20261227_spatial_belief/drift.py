"""If only the present is corrected and old memories stay where they were filed, how much of what is recalled is right? (PLAN.md, question 2.) No network: true walks, drifting motion.

    CUDA_VISIBLE_DEVICES= python drift.py maze|rover FIRST LAST OUT.npz [METRES DEGREES]      # walks FIRST to LAST - 1; how near an old standpoint must be to be recognised, if not as in SPOT
    CUDA_VISIBLE_DEVICES= python drift.py table OUT.npz [OUT.npz ...]

A walk is its true poses (x, y, heading) and what each of the 81 cells showed, measured from the camera: forward, left, up. An agent files each moment under the pose it believes in.
"""
import json, sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[3]
OLD, STEP, FIRST, NEAR = 64, 20, 100, .5                                 # an old memory: more steps ago than this; a frame is asked every STEP steps; right: the surface within NEAR metres
SPOT = {"maze": (1., np.radians(15)), "rover": (3., np.radians(30))}     # an old standpoint this close can be recognised (in the open, from further away) ...
LUCK, EXACT = .5, (.10, np.radians(1.5))                                 # ... and is, each step, with this chance; and how exactly the way from it is then known
ROBOTS = {"good": (.02, .02, 1.), "poor": (.05, .05, 5.)}                # drift: slip (a share of the distance, drawn anew every GROUND metres), noise of each step (a share of it), degrees per 100 m
GROUND, GATE = 20., 16.                                                  # ... and how far off a recognition may be before it isn't believed (squared, in standard deviations, over three numbers: 1 in 1,000)
AGAIN = 30, .6, np.radians(6)                                            # recognitions that say the same: within so many steps, metres and degrees
WAYS = ("exact", "never corrected", "present corrected", "same, recognised visit first", "present and last stretch", "all fitted again")


def turn(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def ahead(pose, step):
    """The pose reached from `pose` by `step`, given in its own axes."""
    return np.concatenate([pose[..., :2] + turn(step[..., :2], pose[..., 2]), pose[..., 2:] + step[..., 2:]], -1)


def between(a, b):
    """The step from pose a to pose b, in a's own axes."""
    return np.concatenate([turn(b[..., :2] - a[..., :2], -a[..., 2]), (b[..., 2:] - a[..., 2:] + np.pi) % (2 * np.pi) - np.pi], -1)


# ---- the walks

def maze(n):
    """Held-out maze n of the frozen panel: poses, cells from the camera, the camera (look), and which cells show a surface."""
    import torch
    g, j = np.load(Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz")["mazes"][n]
    G = torch.load(ROOT / f"artifacts/maze_v2/shard-{int(g):06d}.pt", weights_only=False, mmap=True)["episodes"][int(j)]["geometry"].numpy().astype(np.float64)
    v, x, eye = G[:, :12].reshape(-1, 3, 4), G[:, 12:12 + 324].reshape(-1, 81, 4), G[:, 336:339]
    pose = np.concatenate([eye[:, :2], np.arctan2(v[:, 2, 1], v[:, 2, 0])[:, None]], 1)
    off = x[..., :3] - eye[:, None]
    cells = np.concatenate([turn(off[..., :2], -pose[:, None, 2]), off[..., 2:]], -1)
    # column = u / w: the first row is the focal length times the camera's right side, plus the centre times where it looks; the third is where it looks, a little down in these mazes
    r = v[0, :, :3]
    centre = r[0] @ r[2]
    return pose, cells, (np.linalg.norm(r[0] - centre * r[2]), np.arcsin(-r[2, 2]), centre), x[..., 3] < 25


def rover(n, days=6, size=110.):
    """A rover's outings from one base on open ground: each day it turns once round on the spot, then goes to a random site and back another way. Cells: the ground that a camera 0.9 m up, tilted 15 degrees down and 90 degrees wide, sees up to 12 m away."""
    rng = np.random.default_rng([11, n])
    path, day = [np.zeros(2)], []
    for _ in range(days):
        day.append(len(path) - 1)
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(.6, 1.) * size
        site = r * np.array([np.cos(a), np.sin(a)])
        for goal, side in ((site / 2, 1), (site, 0), (site / 2, -1), (np.zeros(2), 0)):      # out on one side of the straight line, back on the other
            goal = goal + side * rng.uniform(8, 20) * np.array([-np.sin(a), np.cos(a)])
            while np.linalg.norm(goal - path[-1]) > .5:
                was = path[-1] - path[-2] if len(path) > 1 else goal
                to = goal - path[-1]
                way = .8 * was / max(np.linalg.norm(was), 1e-9) + .35 * to / np.linalg.norm(to) + rng.normal(0, .08, 2)
                path.append(path[-1] + .35 * way / np.linalg.norm(way))
    p = np.array(path)
    d = np.diff(p, axis=0, append=p[-1:] + (p[-1:] - p[-2:-1]))
    pose, out, was = np.concatenate([p, np.arctan2(d[:, 1], d[:, 0])[:, None]], 1), [], 0
    for i in day:
        round_ = np.repeat(pose[i:i + 1], 36, 0)
        round_[:, 2] += np.linspace(0, 2 * np.pi, 36, endpoint=False)
        out, was = out + [pose[was:i], round_], i
    pose = np.concatenate(out + [pose[was:]])
    focal, tilt, centre = 4.5, np.radians(15), 4.5
    c, r = np.meshgrid((np.arange(9) + .5 - 4.5) / focal, (np.arange(9) + .5 - 4.5) / focal)
    f, l, u = np.cos(tilt) - np.sin(tilt) * r.ravel(), -c.ravel(), -np.sin(tilt) - np.cos(tilt) * r.ravel()
    far = np.where(u < -1e-3, .9 / np.maximum(-u, 1e-3), 1e3)
    cells = np.stack([f * far, l * far, u * far], -1)
    seen = np.hypot(cells[:, 0], cells[:, 1]) < 12
    return pose, np.broadcast_to(cells, (len(pose), 81, 3)), (focal, tilt, centre), np.broadcast_to(seen, (len(pose), 81))


def look(camera, q):
    """Points in the camera's axes (forward, left, up) -> the cell each falls in (81: none). camera: focal length in cells, how far down it is tilted, its centre."""
    f, tilt, centre = camera
    w, up = np.cos(tilt) * q[..., 0] - np.sin(tilt) * q[..., 2], np.sin(tilt) * q[..., 0] + np.cos(tilt) * q[..., 2]
    ok = w > .05
    c, r = (np.floor(f * z / np.where(ok, w, 1.) + centre) for z in (-q[..., 1], -up))
    return np.where(ok & (c >= 0) & (c < 9) & (r >= 0) & (r < 9), r * 9 + c, 81).astype(int)


# ---- the agent

def sensed(pose, robot, rng):
    """The steps as the agent senses them: the ground slips by another share every GROUND metres."""
    slip, noise, deg = robot
    m = between(pose[:-1], pose[1:])
    d = np.linalg.norm(m[:, :2], axis=1, keepdims=True)
    part = (d.cumsum() // GROUND).astype(int)
    out = m.copy()
    out[:, :2] = m[:, :2] * (1 + slip * rng.standard_normal(part[-1] + 1)[part, None]) + noise * d * rng.standard_normal((len(m), 2))
    out[:, 2:] += np.radians(deg) * np.sqrt(d / 100) * rng.standard_normal((len(m), 1))
    return out


def doubt(d, robot):
    """What a step of length d adds to the doubt (variances forward, left, turn), so that over a long way it comes out right."""
    slip, noise, deg = robot
    v = slip ** 2 * GROUND * d + (noise * d) ** 2 + 1e-6
    return np.stack([v, v, np.radians(deg) ** 2 * d / 100 + 1e-8], -1)


def recognised(pose, wrong, rng, kind):
    """[(now, the old moment taken for this one, the way from it as measured)]: the nearest old standpoint, when there is one close enough and luck has it. A wrong one is any old standpoint, taken for the right one."""
    out = []
    for t in range(OLD + 1, len(pose)):
        old = pose[:t - OLD]
        d = np.linalg.norm(old[:, :2] - pose[t, :2], axis=1)
        a = np.abs((old[:, 2] - pose[t, 2] + np.pi) % (2 * np.pi) - np.pi)
        ok = (d < SPOT[kind][0]) & (a < SPOT[kind][1])
        if ok.any() and rng.random() < LUCK:
            r = int(np.where(ok, d + a, np.inf).argmin())
            way = between(pose[r], pose[t]) + np.r_[rng.normal(0, EXACT[0], 2), rng.normal(0, EXACT[1])]
            out.append((t, int(rng.integers(len(old))) if rng.random() < wrong else r, way))
    return out


def wrap(e):
    e[..., 2] = (e[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return e


def wrap(e):
    e[..., 2] = (e[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return e


def unsure(walk, robot):
    """How unsure one is of the way between two moments with a walk of this length between them (variances of place and heading): a wrong heading carries the place along."""
    slip, noise, deg = robot
    h = np.radians(deg) ** 2 * walk / 100
    return slip ** 2 * GROUND * walk + noise ** 2 * .35 * walk + h * walk ** 2 / 3 + .02 ** 2, h + np.radians(.3) ** 2


def filed(steps, seen, robot, correct, times=()):
    """The poses under which all moments so far are filed, at each of the `times`; the recognitions believed; and at each moment the one believed last (-1: none yet). correct 1: a recognition pulls the present towards
    where that old moment was filed, the more so the less sure one is of the way between the two; one that is too far off for that isn't believed, unless it is the third in a row to say the same; nothing filed is
    touched. 2: the stretch walked since the last recognition bends along with it (its heading first, then its places, evenly over the way), once. 0: neither."""
    n, kept, know, then, old, shots, odd = len(steps) + 1, [], {t: (r, way) for t, r, way in seen}, 0, 0, {}, []
    at, last, gone, ask = np.zeros((n, 3)), np.full(n, -1), np.r_[0, np.linalg.norm(steps[:, :2], axis=1).cumsum()], set(map(int, times))      # then, old: the last recognition: when, and of which moment
    for t in range(1, n):
        at[t], last[t] = ahead(at[t - 1], steps[t - 1]), last[t - 1]
        if t in know:
            r, way = know[t]
            p, h = unsure(min(gone[t] - gone[r], gone[t] - gone[then] + abs(gone[r] - gone[old])), robot)
            e = wrap(ahead(at[r], way) - at[t])
            fits = (e[:2] @ e[:2]) / (p + EXACT[0] ** 2) + e[2] ** 2 / (h + EXACT[1] ** 2) < GATE
            if not fits:
                odd = [o for o in odd if t - o[0] < AGAIN[0] and np.linalg.norm(o[1][:2] - e[:2]) < AGAIN[1] and abs(wrap((o[1] - e)[None])[0, 2]) < AGAIN[2]] + [(t, e)]
                if len(odd) == 3:                                        # it is the agent that is lost
                    fits, p, h = True, 1e3, 1e3
            if fits:
                kept, odd = kept + [(t, r, way)], []
                if correct:
                    at[t] += e * np.array([p / (p + EXACT[0] ** 2)] * 2 + [h / (h + EXACT[1] ** 2)])
                if correct == 2 and t - then > 1 and r <= then:          # (an old moment inside the stretch itself would move with it)
                    part, end = ((gone[then:t + 1] - gone[then]) / max(gone[t] - gone[then], 1e-9))[:, None], at[t].copy()
                    head = at[then:t, 2:] + part[:-1] * (e[2] * h / (h + EXACT[1] ** 2))
                    way_ = np.concatenate([at[then, None, :2], at[then, :2] + turn(steps[then:t, :2], head[:, 0]).cumsum(0)])
                    at[then:t, :2], at[then:t, 2:] = (way_ + part * (end[:2] - way_[-1]))[:-1], head
                last[t], then, old = r, t, r
        if t in ask:
            shots[t] = at[:t + 1].copy()
    return shots if times is not None and len(ask) else at, kept, last


def fitted(at, steps, seen, robot, rounds=6):
    """All poses up to now fitted again, to every step and every recognition, each as exact as it is (Gauss-Newton on the graph of positions), from the poses `at`. A recognition that doesn't fit the others counts for less
    (dynamic covariance scaling, Agarwal et al. 2013)."""
    x, n = at.copy(), len(at)
    i, j = np.r_[np.arange(n - 1), [r for _, r, _ in seen]].astype(int), np.r_[np.arange(1, n), [t for t, _, _ in seen]].astype(int)
    z = np.concatenate([steps] + [w[None] for _, _, w in seen])
    s = np.concatenate([np.sqrt(doubt(np.linalg.norm(steps[:, :2], axis=1), robot)), np.tile([EXACT[0], EXACT[0], EXACT[1]], (len(seen), 1))])
    for _ in range(rounds):
        e = wrap(between(x[i], x[j]) - z)
        c, w = np.cos(x[i, 2]), np.sin(x[i, 2])
        dx = x[j, :2] - x[i, :2]
        A, B = np.zeros((len(i), 3, 3)), np.zeros((len(i), 3, 3))
        B[:, 0, 0], B[:, 0, 1], B[:, 1, 0], B[:, 1, 1], B[:, 2, 2] = c, w, -w, c, 1
        A[:, :2, :2], A[:, 2, 2] = -B[:, :2, :2], -1
        A[:, 0, 2], A[:, 1, 2] = -w * dx[:, 0] + c * dx[:, 1], -c * dx[:, 0] - w * dx[:, 1]
        k = s.copy()
        k[n - 1:] /= np.minimum(1, 20 / (10 + (e[n - 1:] ** 2 / s[n - 1:] ** 2).sum(1)))[:, None]
        A, B, e = A / k[..., None], B / k[..., None], e / k
        row = np.arange(3 * len(i)).reshape(-1, 3, 1).repeat(3, 2)
        col = lambda k: (3 * k[:, None, None] + np.arange(3)).repeat(3, 1)
        J = sp.csc_matrix((np.r_[A.ravel(), B.ravel()], (np.r_[row.ravel(), row.ravel()], np.r_[col(i).ravel(), col(j).ravel()])), (3 * len(i), 3 * n))
        J = J[:, 3:]                                                     # (the first pose stays)
        x[1:] -= splu((J.T @ J + 1e-9 * sp.eye(3 * n - 3)).tocsc()).solve(J.T @ e.ravel()).reshape(-1, 3)
    return x


def asked(t, pose, cells, seen, focal, at, visit=-1):
    """The frame t asks: for each of its cells, is the newest memory filed there the right surface; is any; and how many of them are. visit: the memories within OLD steps of this moment come first."""
    k = t - OLD
    world = np.concatenate([turn(cells[:k, :, :2], pose[:k, None, 2]) + pose[:k, None, :2], cells[:k, :, 2:]], -1)       # what each memory truly showed
    me = np.concatenate([turn(cells[t, :, :2], pose[t, 2]) + pose[t, :2], cells[t, :, 2:]], -1)
    lie = turn(cells[:k, :, :2], at[:k, None, 2]) + at[:k, None, :2]                                                     # ... and where it was filed
    c = look(focal, np.concatenate([turn(lie - at[t, :2], -at[t, 2]), cells[:k, :, 2:]], -1))
    c[~seen[:k]] = 81
    r, s = np.nonzero(c < 81)
    c = c[r, s]
    right = (np.linalg.norm(world[r, s] - me[c], axis=1) < NEAR) & seen[t, c]
    n, good = np.bincount(c, minlength=81), np.bincount(c, right, 81)
    newest = np.zeros(81, bool)
    order = np.argsort((visit >= 0) & (np.abs(r - visit) <= OLD), kind="stable")                                         # (the last one written wins: the newest, or the newest of that visit)
    newest[c[order]] = right[order]
    return newest, good > 0, good / np.maximum(n, 1)


def run(kind, first, last, out):
    rows = []
    for n in range(first, last):
        pose, cells, focal, seen = (maze if kind == "maze" else rover)(n)
        pose = np.concatenate([pose[:, :2], np.unwrap(pose[:, 2])[:, None]], 1)
        pose = np.concatenate([turn(pose[:, :2] - pose[0, :2], -pose[0, 2]), pose[:, 2:] - pose[0, 2]], 1)               # from the start's point of view
        times = np.arange(FIRST, len(pose), STEP * (1 if kind == "maze" else 4))
        for a, (robot, drift) in enumerate(ROBOTS.items()):
            for b, wrong in enumerate((0., .1)):
                rng = np.random.default_rng([n, a])                      # (the same steps and luck, with and without mistakes)
                steps, hits = sensed(pose, drift, rng), recognised(pose, wrong, rng, kind)
                blind, (still, kept, last_), late = filed(steps, hits, drift, 0, times)[0], filed(steps, hits, drift, 1, times), filed(steps, hits, drift, 2, times)[0]
                for t in times:
                    ex = asked(t, pose, cells, seen, focal, pose)
                    ask = ex[1]                                          # the cells whose surface it has truly seen before
                    if not ask.any():
                        continue
                    known = [h for h in kept if h[0] <= t]
                    z = blind[t], still[t], still[t], late[t], fitted(still[t], steps[:t], known, drift)
                    ways = ex, *(asked(t, pose, cells, seen, focal, x, v) for x, v in zip(z, (-1, -1, last_[t], -1, -1)))
                    err = [0.] + [np.linalg.norm(x[t, :2] - pose[t, :2]) for x in z]
                    since = t - max([h[0] for h in known], default=0)
                    for w, (new, any_, share) in enumerate(ways):
                        rows.append((n, a, b, t, w, ask.sum(), new[ask].sum(), any_[ask].sum(), share[ask].sum(), err[w], since))
        print(f"{kind} {n}: {len(pose)} steps, {len(hits)} recognitions, {len(kept)} believed", flush=True)
    np.savez_compressed(out, rows=np.array(rows, np.float32), kind=kind)


def table(*paths):
    for kind in ("maze", "rover"):
        rows = [z["rows"] for z in map(np.load, paths) if str(z["kind"]) == kind]
        if not rows:
            continue
        r = np.concatenate(rows)
        ids = np.unique(r[:, 0])
        draw = np.random.default_rng(0).integers(len(ids), size=(2000, len(ids)))
        for a, robot in enumerate(ROBOTS):
            for b, label in enumerate(("every recognition right", "one in ten wrong")):
                print(f"\n{kind}, {len(ids)} walks, {robot} robot, {label}\n{'':30s}{'newest is right':>26s}{'any is right':>16s}{'share right':>14s}{'behind all fitted again':>30s}{'off by (median, m)':>20s}")
                of = lambda w, c: np.array([r[(r[:, 0] == i) & (r[:, 1] == a) & (r[:, 2] == b) & (r[:, 4] == w), c].sum() for i in ids])
                best = of(len(WAYS) - 1, 6)
                for w, name in enumerate(WAYS):
                    k, n = of(w, 6), of(w, 5)
                    ci = np.percentile(k[draw].sum(1) / n[draw].sum(1), [2.5, 97.5]) * 100
                    gap = np.percentile((best[draw].sum(1) - k[draw].sum(1)) / n[draw].sum(1), [2.5, 97.5]) * 100
                    e = r[(r[:, 1] == a) & (r[:, 2] == b) & (r[:, 4] == w), 9]
                    print(f"{name:30s}{100 * k.sum() / n.sum():9.1f} [{ci[0]:.1f}, {ci[1]:.1f}]{100 * of(w, 7).sum() / n.sum():16.1f}{100 * of(w, 8).sum() / n.sum():14.1f}"
                          f"{100 * (best.sum() - k.sum()) / n.sum():14.1f} [{gap[0]:.1f}, {gap[1]:.1f}]{np.median(e):20.2f}")


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] != "table":
        SPOT[sys.argv[1]] = float(sys.argv[5]), np.radians(float(sys.argv[6]))
    table(*sys.argv[2:]) if sys.argv[1] == "table" else run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
