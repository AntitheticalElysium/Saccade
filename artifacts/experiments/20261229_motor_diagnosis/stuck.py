"""Where and how December's motor gets stuck: its own games (`as it is`, steer.py) beside its answers on recorded walks it never saw (recorded.py).

    python stuck.py [SIZE]             # numpy only, a minute. The maps (maps.py) serve this reading; nothing here was seen by the motor
    MOTOR=NAME python stuck.py ...     # another motor's: OUT/NAME (steer.py)
"""
import os, sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

RUNS = Path.home() / ".cache/saccade_runs"
OUT = RUNS / "20261229_motor_diagnosis"
GAMES = OUT / os.environ.get("MOTOR", "")                                # a motor's games, and its answers on recorded walks
ANSWERS = (GAMES if "MOTOR" in os.environ else RUNS / "20261224_maze_motor/first") / "recorded-dev.pt"
SIDE = np.array([0, 0, 1, -1, 1, -1, 0])                                 # commands: none, forward, left, right, forward + left, forward + right; 6: no lesson
WINDOW, FLIPS, NEAR = 12, 4, 0.5                                         # stuck: in 12 commands it changes the side of its turns 4 times or more, and stays within half a metre
wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi


def stuck(a, xy):
    s, flip, last, out = SIDE[a], np.zeros(len(a)), 0, np.zeros(len(a), bool)
    for t in np.flatnonzero(s):
        flip[t], last = last and s[t] != last, s[t]
    for t in range(len(a) - WINDOW):
        if flip[t:t + WINDOW].sum() >= FLIPS and np.linalg.norm(xy[t:t + WINDOW + 1] - xy[t], axis=1).max() < NEAR:
            out[t:t + WINDOW] = True
    return out


def beside(L, s):
    """The open squares next to s (the outer wall isn't in the map)."""
    return [n for n in ((s[0] + a, s[1] + b) for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0))) if 0 <= n[0] < len(L) and 0 <= n[1] < len(L) and L[n]]


def spinning(yaw, xy, least=2 * np.pi):
    """The steps of every stretch in which the body turns one way for more than a full circle without going a metre."""
    d, on, s = np.diff(yaw), np.zeros(len(yaw) - 1, bool), 0
    while s < len(d):
        e = s
        while e < len(d) and np.sign(d[e]) == np.sign(d[s]) and abs(d[e]) > 0.05 and np.linalg.norm(xy[e + 1] - xy[s]) < 1:
            e += 1
        on[s:e] = abs(yaw[e] - yaw[s]) > least
        s = max(e, s + 1)
    return on


def distances(L, goal):
    D, queue = np.full(L.shape, 999), deque([goal])
    D[goal] = 0
    while queue:
        s = queue.popleft()
        for n in beside(L, s):
            if D[n] == 999:
                D[n] = D[s] + 1
                queue.append(n)
    return D


def clear(L, a, b):
    """May the body walk straight from a to b (squares)? 0.18: half its width, as the teacher's."""
    v = b - a
    side = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-6) * 0.18
    q = np.clip(((a + np.linspace(0, 1, 40)[:, None] * v)[None] + np.array([[-1.], [0], [1]])[..., None] * side).reshape(-1, 2).astype(int), 0, len(L) - 1)
    return bool(L[q[:, 1], q[:, 0]].all())


def geometry(g, L, objects):
    """Adds, at each step: the direction of the thing asked for and of the true shortest way to it (radians off its nose, left positive), how many squares that is, whether a wall is between."""
    n, T, memo, out = len(L), len(g["a"]), {}, []
    at, things = g["xy"][:T] / 2 + n / 2, objects[:, :2] / 2 + n / 2
    for p, yaw, k in zip(at, g["yaw"], g["goal"]):
        thing = things[k]
        D = memo.setdefault(k, distances(L, (int(thing[1]), int(thing[0]))))
        path = [(int(p[1]), int(p[0]))]
        while D[path[-1]] > 0 and len(path) < 90:
            path.append(min(beside(L, path[-1]), key=D.__getitem__))
        ends = [np.array(q[::-1]) + 0.5 for q in path[1:]] or [thing]
        ends[-1], to = thing, ends[0]
        for q in ends[1:]:
            if not clear(L, p, q):
                break
            to = q
        out.append([*(wrap(np.arctan2(*(q - p)[::-1]) - yaw) for q in (thing, to)), D[path[0]], not clear(L, p, thing)])
    g.update(zip(("thing", "way", "squares", "wall"), np.array(out, float).T))
    g["wall"], g["stuck"] = g["wall"] > 0, stuck(g["a"], g["xy"])
    return g


def own(size=9, change="as_it_is"):
    maps, out = np.load(OUT / f"maps-{size}.npz"), []
    for path in sorted(GAMES.glob(f"{change}-{size}-*.pt"), key=lambda p: int(p.stem.split("-")[-1])):
        for k, g in enumerate(torch.load(path, weights_only=False), int(path.stem.split("-")[-1])):
            view = g["geometry"][:, :12].reshape(-1, 3, 4)[:, 2]         # the way it faces
            g = dict(a=g["a"], y=g["word"][:, 0], known=g["word"][:, 1] > 0, shown=g["word"][:, 2] > 0, p=g["p"], goal=g["goal"][:-1].astype(int), r=g["r"], xy=g["geometry"][:, -6:-4],
                     yaw=np.unwrap(np.arctan2(view[:, 1], view[:, 0])))
            out.append(geometry(g, maps[f"{k}_layout"], maps[f"{k}_objects"]) | dict(body=g["a"]))
    return out


def recorded(size=9, answers=ANSWERS):
    """Its answers on 96 recorded walks, asked again for other things. The body (`body`) does what the walk's own player commanded."""
    out = []
    for r in torch.load(answers, weights_only=False):
        g, j = r["key"].split(":")[1:]
        with np.load(RUNS / f"20261223_maze_judge/raw/raw-{int(g):05d}.npz") as z:
            L, objects, cam, rot, body = (z[f"{j}_{k}"] for k in ("layout", "objects", "cam", "rot", "action"))
        if len(L) == size:
            T, rot = len(r["goal"]), rot.reshape(-1, 3, 3)
            g = dict(a=r["logits"].argmax(1), y=r["teach"].astype(int), known=r["known"] > 0, shown=r["shown"] > 0, p=torch.softmax(torch.as_tensor(r["logits"]), -1).numpy(), goal=r["goal"].astype(int),
                     xy=cam[:T + 1, :2], yaw=np.unwrap(np.arctan2(-rot[:, 1, 2], -rot[:, 0, 2]))[:T + 1])
            out.append(geometry(g, L, objects) | dict(body=body[:T].astype(int), stuck=np.zeros(T, bool)))
    return out


def scripted(size, n):
    """The teacher that forgets walls (forgets.py), in the same mazes."""
    maps, z = np.load(OUT / f"maps-{size}.npz"), np.load(OUT / f"forgets_{n}-{size}.npz")
    return [geometry({q: z[f"{k}_{q}"] for q in ("a", "y", "goal", "r", "xy")} | dict(known=z[f"{k}_known"] > 0, shown=z[f"{k}_shown"] > 0, yaw=np.unwrap(z[f"{k}_yaw"]), body=z[f"{k}_a"]), maps[f"{k}_layout"],
                     maps[f"{k}_objects"]) for k in range(sum(q.endswith("_yaw") for q in z.files))]


cat = lambda E, k: np.concatenate([e[k][:len(e["a"])] for e in E])
pc = lambda x: f"{100 * np.mean(x):.0f}%" if len(x) else "-"


def visits(E):
    """A weight per step, so that a stay in one place about one thing counts once, however long it lasts."""
    out = []
    for e in E:
        w, s, T = np.zeros(len(e["a"])), 0, len(e["a"])
        for t in range(1, T + 1):
            if t == T or np.linalg.norm(e["xy"][t] - e["xy"][s]) > 1 or e["goal"][t] != e["goal"][s]:
                w[s:t], s = 1 / (t - s), t
        out.append(w)
    return np.concatenate(out)


def main(size=9):
    A, R = own(size), recorded(size)
    a, y, known, shown, on, thing, way, squares, wall, p = (cat(A, k) for k in ("a", "y", "known", "shown", "stuck", "thing", "way", "squares", "wall", "p"))
    hid, ok, s, ys, deg = known & ~shown, y < 6, SIDE[a], SIDE[y], lambda x: np.abs(np.degrees(x))
    score, share = np.array([e["r"].sum() for e in A]), np.array([e["stuck"].mean() for e in A])
    print(f"{len(A)} games of its own in {size}x{size} mazes, score {score.mean():.1f}\n\n1. Its time. Stuck (turning left and right on the spot) in {pc(on)} of its steps; in the {(score <= 7).sum()} games with 7 rewards or fewer "
          f"{pc(share[score <= 7])}, in the others {pc(share[score > 7])}. Correlation of score and share {np.corrcoef(score, share)[0, 1]:.2f}")
    print(f"   there it knows the thing's place and doesn't see it: {pc(hid[on])}; it explores: {pc(~known[on] & ~shown[on])}; its probabilities (none, forward, left, right, forward + left, forward + right): {p[on].mean(0).round(2)}")
    say = lambda name, q: print(f"   {name:34s} like the teacher: its games, not stuck {pc((a == y)[q & ok & ~on])}; stuck {pc((a == y)[q & ok & on])}", end="")
    print("\n2. Is it lost in its own games in general?")
    ra, ry, rk, rs = (cat(R, k) for k in ("a", "y", "known", "shown"))
    for name, q, rq in (("the thing is in view", shown, rs), ("it must remember it", hid, rk & ~rs), ("it explores", ~known & ~shown, ~rk & ~rs)):
        say(name, q)
        print(f"; recorded walks {pc((ra == ry)[rq & (ry < 6)])}")
    q = on & hid
    print(f"\n3. Where it gets stuck (thing known, out of view). A wall between: {pc(wall[q])}; {np.median(squares[q]):.0f} squares to go; the thing lies {np.median(deg(thing[q])):.0f} degrees off its nose "
          f"{np.percentile(deg(thing[q]), [25, 75]).round().astype(int).tolist()}, the way there starts at {np.median(deg(way[q])):.0f} {np.percentile(deg(way[q]), [25, 75]).round().astype(int).tolist()}")
    t = q & (s != 0) & wall
    print(f"   its turns there go toward the thing in {pc((s == np.sign(thing))[t])}, toward the way in {pc((s == np.sign(way))[t])}, to the teacher's side in {pc((s == ys)[t & (ys != 0)])}")
    print("\n4. Like with like: when both turn, to the teacher's side (and the share of such moments); it must remember the thing")
    head = ("way open", "wall, thing and way on one side", "wall, on opposite sides", "... the way over 60 degrees off", "facing the thing, way over 60 off")
    print(f"   {'':46s}" + "".join(f"{h:>36s}" for h in head))
    for name, E, w in (("recorded walks", R, None), ("its own games", A, None), ("recorded walks, a stay counts once", R, visits(R)), ("its own games, a stay counts once", A, visits(A))):
        ea, ey, ek, es, et, ew, el = (cat(E, k) for k in ("a", "y", "known", "shown", "thing", "way", "wall"))
        w, h, opp, turn = np.ones(len(ea)) if w is None else w, ek & ~es & (ey < 6), np.sign(et) != np.sign(ew), (SIDE[ea] != 0) & (SIDE[ey] != 0)
        rows = [h & ~el, h & el & ~opp, h & el & opp, h & el & opp & (np.abs(ew) > np.pi / 3), h & el & (np.abs(et) < np.pi / 6) & (np.abs(ew) > np.pi / 3)]
        print(f"   {name:46s}" + "".join(f"{100 * np.average((SIDE[ea] == SIDE[ey])[q & turn], weights=w[q & turn]):28.0f}% ({100 * w[q].sum() / w[h].sum():3.0f}%)" for q in rows))
    print("\n5. How sure of the way? P(to the way's side) - P(to the other), each stay of 20 stuck steps or more counting once, by the step since it came to the place")
    stays = []
    for e in A:
        m, u = (e["p"][:, [2, 4]].sum(1) - e["p"][:, [3, 5]].sum(1)) * np.sign(e["way"]), 0
        for t in np.flatnonzero(e["stuck"]):
            if t < u:
                continue
            u = t
            while u < len(m) and e["stuck"][u]:
                u += 1
            v = t
            while v and np.linalg.norm(e["xy"][v - 1] - e["xy"][t]) < 1:
                v -= 1
            k = np.arange(v, u)
            if u - t >= 20 and (e["known"][k] & ~e["shown"][k] & e["wall"][k]).mean() > 0.8:
                stays.append(m[v:u])
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 50), (50, 200)):
        x = np.array([m[lo:hi].mean() for m in stays if len(m) >= (lo + hi) / 2])
        print(f"   steps {lo:3d} to {hi:3d}: {x.mean():+.2f} +- {x.std() / len(x) ** 0.5:.2f} ({len(x)} stays)")
    k, w = (cat(R, n) for n in ("wall", "way"))
    m = (cat(R, "p")[:, [2, 4]].sum(1) - cat(R, "p")[:, [3, 5]].sum(1)) * np.sign(w)
    q = rk & ~rs & k & (np.abs(w) > np.pi / 3) & (ry < 6)
    print(f"   recorded walks, a wall between and the way over 60 degrees off: {m[q].mean():+.2f}")
    print("\n6. Do its lessons show a choice carried through? Both turning on the spot, the thing known and out of view: the teacher's next word is to the side ...")
    for name, E, k in (("the body has just turned to, recorded walks", R, "body"), ("the body has just turned to, its own games", A, "body"), ("of its own word before (a teacher that is obeyed)", A, "y")):
        last, now = np.concatenate([np.r_[6, e[k][:-1]] for e in E]), cat(E, "y")
        q = np.isin(last, (2, 3)) & np.isin(now, (2, 3)) & cat(E, "known") & ~cat(E, "shown")
        print(f"   {name:52s} {pc((last == now)[q])} of {q.sum()}")
    rb = cat(R, "body")
    print(f"   on recorded walks the body does what the teacher says in {pc((rb == ry)[ry < 6])} of the moments")


BINS = (0, 30, 60, 90, 120, 180.1)


def turned(E):
    """Where it must remember the thing: how many degrees the way there turns from the thing's own direction, and which steps these are."""
    return np.abs(np.degrees(wrap(cat(E, "way") - cat(E, "thing")))), cat(E, "known") & ~cat(E, "shown") & (cat(E, "y") < 6)


def way_or_thing(size=9):
    """Does it go by the way there, or by where the thing is?"""
    sets = {"the motor, recorded walks, small mazes": recorded(9), "the motor, recorded walks, large mazes": recorded(15), "the motor, its own games": own(size)}
    sets |= {f"the teacher, forgetting walls {'out of view' if n == 0 else f'after {n} steps'}, its own games": scripted(size, n) for n in (0, 64) if (OUT / f"forgets_{n}-{size}.npz").exists()}
    head = "".join(f"{f'{a}-{int(b)}':>10s}" for a, b in zip(BINS, BINS[1:]))
    print(f"\n7. It must remember the thing. Like the teacher, by how many degrees the way there starts from the thing's own direction\n{'':66s}{head}")
    for name, E in sets.items():
        (angle, q), right, s, y = turned(E), cat(E, "a") == cat(E, "y"), SIDE[cat(E, "a")], SIDE[cat(E, "y")]
        cells = [q & (angle >= a) & (angle < b) for a, b in zip(BINS, BINS[1:])]
        print(f"   {name:63s}" + "".join(f"{100 * right[c].mean():9.0f}%" for c in cells))
        print(f"   {'   to the teacher side, when both turn':63s}" + "".join(f"{100 * (s == y)[c & (s != 0) & (y != 0)].mean():9.0f}%" for c in cells))
        print(f"   {'   how often such a moment comes':63s}" + "".join(f"{100 * c.sum() / q.sum():9.0f}%" for c in cells))


def things(size=9):
    """How long does it remember where a thing is? Recorded walks, the thing known and out of view, nothing in between: when both turn, to the teacher's side, by how long ago the thing was last in view."""
    facts, age, right = torch.load(RUNS / "20261224_maze_motor/facts.pt", weights_only=False), [], []
    rows = torch.load(ANSWERS, weights_only=False)
    for e, r in zip(recorded(size), [r for r in rows if len(facts[r["key"]]["colours"]) == {9: 3, 15: 6}[size]], strict=True):
        shown, a = facts[r["key"]]["shown"].numpy() > 0, np.zeros(len(e["a"]))
        last = np.full(shown.shape[1], -10 ** 6)
        for t, k in enumerate(e["goal"]):
            a[t], last[shown[t]] = t - last[k], t
        q = e["known"] & ~e["shown"] & (e["y"] < 6) & ~e["wall"] & (SIDE[e["a"]] != 0) & (SIDE[e["y"]] != 0)
        age.append(a[q]), right.append((SIDE[e["a"]] == SIDE[e["y"]])[q])
    age, right = np.concatenate(age), np.concatenate(right)
    print(f"\n9. {size}x{size}, recorded walks, the way to the thing open. To the right side, the thing last seen " + ", ".join(
        f"{name}: {pc(right[q])} of {q.sum()}" for name, q in (("in the last 4 frames", age < 5), ("5 to 16 frames ago", (age >= 5) & (age < 17)), ("17 to 64", (age >= 17) & (age < 65)), ("longer ago", age >= 65))))


def same_mazes(size=9):
    """The teacher with one defect beside the motor, maze by maze."""
    A, B, T = own(size), scripted(size, 0), scripted(size, "all")
    a, b, t = (np.array([e["r"].sum() for e in E]) for E in (A, B, T))
    r = lambda x, y: np.corrcoef(x, y)[0, 1]
    dice = np.random.default_rng(0).integers(len(a), size=(20000, len(a)))
    ci = lambda x, y: np.percentile([r(x[i], y[i]) for i in dice[:4000]], [2.5, 97.5]).round(2).tolist()
    print(f"\n8. The same {len(a)} mazes. Scores: the motor {a.mean():.1f}; the teacher {t.mean():.1f}; the teacher forgetting the walls out of its view {b.mean():.1f}")
    print(f"   stuck on the spot: {pc(cat(A, 'stuck'))}, {pc(cat(T, 'stuck'))}, {pc(cat(B, 'stuck'))} of their steps")
    print(f"   the motor's score goes with the forgetful teacher's: {r(a, b):.2f} {ci(a, b)}; with the teacher's: {r(a, t):.2f} {ci(a, t)}; with the first, the second held fixed: "
          f"{(r(a, b) - r(a, t) * r(b, t)) / ((1 - r(a, t) ** 2) * (1 - r(b, t) ** 2)) ** 0.5:.2f}")
    low = b <= 7
    print(f"   where the forgetful teacher gets 7 or fewer ({low.sum()} mazes) the motor gets {a[low].mean():.1f}; elsewhere {a[~low].mean():.1f}")
    e = cat(B, "stuck") & cat(B, "known") & ~cat(B, "shown")
    deg = lambda k: np.percentile(np.abs(np.degrees(cat(B, k)[e])), [25, 50, 75]).round().astype(int).tolist()
    print(f"   where the forgetful teacher hesitates: a wall between {pc(cat(B, 'wall')[e])}; the thing {deg('thing')} degrees off its nose, the way there {deg('way')} (quartiles)")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    main(size), way_or_thing(size), things(9), things(15)
    if (OUT / f"forgets_all-{size}.npz").exists():
        same_mazes(size)
