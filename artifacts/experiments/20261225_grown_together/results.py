"""The night's readings in tables, from what the judges saved: nothing is read from the agents here.

    CUDA_VISIBLE_DEVICES= NEW=1 ./run.sh craftax|maze results.py [FOLDER] > readings-WORLD.md
"""
import functools, json, sys
from pathlib import Path

import numpy as np
import torch

import by_heart as H, codex_pairs as C, exam as E, judge as J, pairs as P
from saccade import data as D, model as M, motor as MO, watch as WA

WORLD = next(a for a in ("craftax", "maze") if a in str(Path(M.__file__)))
OUT = Path(next(iter(sys.argv[1:]), E.RUNS / "20261225_grown_together"))
LOG = J.TR.ROOT / f"artifacts/saccade_asking_{WORLD}/p1_world1"
AGES = {"01": "a tenth", "02": "a fifth", "03": "three tenths", "04": "two fifths"}      # (the last two: the mazes only)
NAMES = {"denoiser": "the denoiser", "mamba": "Mamba", "motor": "the motor"}


def load(name):
    p = OUT / f"{WORLD}-{name}.npz"
    return np.load(p) if p.exists() else None


def cell(v, times=1., sign=False, digits=1):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(times * v[0])} [{f.format(times * v[1])}, {f.format(times * v[2])}]"


def row(*cells):
    print("| " + " | ".join(str(c) for c in cells) + " |")


def head(*cells):
    row(*cells), print("|---|" + "---:|" * (len(cells) - 1))


def beside(a, b, k, draws=4000):
    """What being hidden adds to the error of a place (its error less the error in view, the same agent), the new agent's over today's; worlds drawn again. How well an agent draws anything at
    all moves from one checkpoint to the next; this leaves it out. (Until Codex's review I divided by the error in view, as if both were of one kind.)"""
    x = np.stack([v for c, z in ((k, a), (k, b), (0, a), (0, b)) for v in J.pull(z, c, 3)]).astype(float)      # sums and numbers: hidden new, hidden today's, in view new, in view today's
    on = np.flatnonzero(x[1])
    i = on[np.random.default_rng(0).integers(len(on), size=(draws, len(on)))]
    of = lambda y: (y[0] / y[1] - y[4] / y[5]) / (y[2] / y[3] - y[6] / y[7])
    return of(x[:, on].sum(1)), *np.percentile(of(x[:, i].sum(-1)), [2.5, 97.5])


def places():
    """Claim 1."""
    for ck, age in AGES.items():
        a, b = load(f"{ck}-places"), load(f"{ck}-places-today")
        if a is None or b is None:
            continue
        assert np.array_equal(a["rows"][:, :3], b["rows"][:, :3]), "not the same cells"
        print(f"\n**Claim 1, after {age} of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory\n")
        head("Cells", "How many", "New / today's, with memory", "what being hidden adds: new / today's", "New / today's, without memory", "Without memory: new", "today's", "New / today's, drawn from pure noise")
        for k, name in enumerate(J.KINDS):
            n = J.pull(a, k, 3)[1]
            if n.sum() < 50:
                continue
            r = lambda x, c, y, d: cell(J.ratio(J.pull(x, k, c)[0], J.pull(y, k, d)[0]), digits=3 if x is not y else 2)
            row(name, f"{n.sum():,}", r(a, 3, b, 3), cell(beside(a, b, k), digits=3) if k else "", r(a, 4, b, 4), r(a, 4, a, 3) + "×", r(b, 4, b, 3) + "×", r(a, 5, b, 5))


@functools.cache
def games():
    """The exam's held-out worlds, each a list of its lives."""
    return E.games(torch.load(LOG / "ckpt_01.pt", weights_only=False, map_location="cpu", mmap=True)["cfg"])


@functools.cache
def asked(i):
    """The mazes: what the exam's world i is asked for at each frame, and what that pays (drawn as in exam.lived)."""
    s = WA.Lessons(games()[i], 1, 0, i, None)
    v = s.visits[s.cur[0][1]]
    return np.asarray(v["goal"]), np.asarray(v["reward"])


def exam(ck):
    """The motor's answers at a checkpoint, and the names of the conditions. The mazes': what is best, and what a moment needs, is told again by the teacher who gave the lessons
    (needs_maze.py); the losses in nats, saved for the other teacher's word, are left out."""
    z = load(f"{ck}-motor")
    if z is None:
        return None, []
    return graded(z["rows"]), [str(n) for n in z["names"]]


def graded(r):
    """An exam's moments, the mazes' told by the teacher who gave the lessons."""
    r = r.copy()
    for i in np.unique(r[:, 0]).astype(int) if WORLD == "maze" else ():
        on = r[:, 0] == i
        best, need = E.needs(games()[i], asked(i)[0])
        r[on, 2], r[on, 3] = need[r[on, 1].astype(int)], best[r[on, 1].astype(int)]
    return r


def motor():
    """Claims 2 and 3."""
    for ck, age in AGES.items():
        r, names = exam(ck)
        if r is None:
            continue
        n, asleep = len(names), sleeping(r) if WORLD == "craftax" else None
        awake = [] if asleep is None else [(" Awake only: the game ignores what a sleeper commands, so what is best there means nothing (seen after the readings).", ~asleep)]
        for which, on in [("", np.ones(len(r), bool)), *awake]:
            print(f"\n**Claims 2 and 3, the motor, after {age}.**{which} How often it does what is best, in %, and the points it loses when something is taken from it ({len(np.unique(r[:, 0]))} held-out worlds)\n")
            groups = [r[on & (r[:, 2] == k)] for k in range(2)]
            nats = groups * (WORLD == "craftax")
            head("", *(f"{name} ({len(q):,} moments)" for name, q in zip(E.NEEDS, groups)), *(f"{name}, in nats" for name, _ in zip(E.NEEDS, nats)))
            right = [(q[:, 4 + n:] == q[:, 3:4]).astype(float) for q in groups]
            row("as it is", *(cell(E.drawn(x[:, 0], q[:, 0]), 100) for x, q in zip(right, groups)), *(f"{-q[:, 4].mean():.3f}" for q in nats))
            for c in range(1, n):
                row(names[c], *(cell(E.drawn(x[:, 0] - x[:, c], q[:, 0]), 100, True) for x, q in zip(right, groups)), *(cell(E.drawn(q[:, 4] - q[:, 4 + c], q[:, 0]), 1, True, 3) for q in nats))


def paid():
    """The mazes, seen after the readings: a thing that the teacher has noticed and that has been out of view for 65 steps or more. Has going for it, under this same instruction, already
    paid in this maze? First how each reading moved from one checkpoint to the next, then all of them at each."""
    curve, kept = {}, {}
    for ck, age in AGES.items() if WORLD == "maze" else ():
        r, names = exam(ck)
        if r is None:
            continue
        n, (far, before, shown) = len(names), np.zeros((3, len(r)), bool)
        for i in np.unique(r[:, 0]).astype(int):
            (goal, reward), f, on = asked(i), WA.facts()[games()[i][0].key], r[:, 0] == i
            t = r[on, 1].astype(int)
            u = np.minimum(t, games()[i][0].T - 1)
            seen = f["shown"].numpy() > 0
            last, shown[on] = np.maximum.accumulate(np.where(seen, np.arange(len(seen))[:, None], -1), 0)[u, goal[t]], seen[u, goal[t]]
            far[on] = (f["noticed"].numpy()[u, goal[t]] > 0) & (last >= 0) & (u - last >= 65)
            pays = [(k, goal[k - 1]) for k in np.flatnonzero(reward > 0)]                           # (a reward arrives with the frame after)
            before[on] = [any(k <= a and g == goal[a] for k, g in pays) for a in t]
        far, shown = far & (r[:, 3] < WA.MAZE_LOST), shown & (r[:, 3] < WA.MAZE_LOST)
        many = lambda q: {i for i in np.unique(r[q, 0]) if (q & (r[:, 0] == i)).sum() > 20}
        same = np.isin(r[:, 0], list(many(far & before) & many(far & ~before)))
        print(f"\n**The thing asked for in view, or unseen for 65 steps or more, after {age}** (seen after the readings). How often the motor does what is best, in %, and the points it loses\n")
        groups = [("in view", shown)] + [("unseen, " + what, far & q) for what, q in (("never paid", ~before), ("has paid before", before), ("the same mazes, never paid", same & ~before),
                                                                                       ("the same mazes, has paid", same & before))]
        head("", *(f"{what} ({q.sum():,} moments, {len(np.unique(r[q, 0]))} mazes)" for what, q in groups))
        right = (r[:, 4 + n:] == r[:, 3:4]).astype(float)
        curve[age] = [cell(E.drawn(right[q, 0] - right[q, c] * (c > 0), r[q, 0]), 100, c > 0) for _, q in [("", r[:, 2] == 0), *groups[:3]] for c in (0, 1)]
        for c, name in enumerate(names):
            row(name if c else "as it is", *(cell(E.drawn(right[q, 0] - right[q, c] * (c > 0), r[q, 0]), 100, c > 0) for _, q in groups))
        kept[age] = (right[:, 0], right[:, 1], right[:, names.index("none")]), r[:, 0], [("all its lessons", r[:, 3] < WA.MAZE_LOST), ("an old memory is needed (the mark)", r[:, 2] == 0), *groups[:3]]
        if names and age == list(AGES.values())[-1]:
            print(f"\n**The thing in view, by how long it has been, after {age}** (seen after the readings). How often it does what is best, in %, as it is and with nothing to recall\n")
            head("", "moments", "as it is", "with nothing to recall")
            since = np.zeros(len(r))
            for a in np.flatnonzero(shown):
                (goal, _), t = asked(int(r[a, 0])), int(r[a, 1])
                here = (WA.facts()[games()[int(r[a, 0])][0].key]["shown"].numpy()[:t + 1, goal[t]] > 0) & (goal[:t + 1] == goal[t])
                since[a] = np.argmin(here[::-1]) if not here.all() else t + 1
            for lo, hi in ((1, 2), (3, 6), (7, 1000)):
                q = shown & (since >= lo) & (since <= hi)
                row(f"for {lo} or {hi} steps" if hi == 2 else f"for {lo} to {hi} steps" if hi < 1000 else f"for {lo} steps or more", int(q.sum()), *(cell(E.drawn(v[q], r[q, 0]), 100) for v in (right[:, 0], right[:, names.index("none")])))
    if curve:
        print("\n**The motor, from one checkpoint to the next.** How often it does what is best, in %; and what another maze's memories cost it, in points\n")
        head("", *curve)
        for i, what in enumerate(("an old memory is needed (the mark)", "the thing asked for is in view", "unseen, never paid", "unseen, has paid before")):
            for c, of in enumerate(("right", "another maze's memories cost")):
                row(f"{what}: {of}", *(v[2 * i + c] for v in curve.values()))
    if len(kept) > 2:
        a, b = list(kept)[1], list(kept)[-1]
        print(f"\n**What it gained, from {a} to {b},** in points, on the same moments: as it is, and with what it recalls taken away. If it gains nothing without its own memories, it gained by recalling\n")
        head("", "as it is", "with another maze's memories", "with nothing to recall", "what another maze's memories cost", "that cost grew in")
        (v, on, sets), (u, _, _) = kept[b], kept[a]
        for what, q in sets:
            cost = ((v[0] - v[1]) - (u[0] - u[1]))[q]
            each = np.array([cost[on[q] == i].mean() for i in np.unique(on[q])])
            row(f"{what} ({q.sum():,})", *(cell(E.drawn((x - y)[q], on[q]), 100, True) for x, y in zip(v, u)), cell(E.drawn(cost, on[q]), 100, True), f"{(each > 0).sum()} of {len(each)} mazes")


def told():
    """The mazes: does it do as it is told? The same walk under two instructions (pairs.py), checkpoint by checkpoint."""
    read = {age: P.pairs(z["rows"]) for ck, age in AGES.items() if WORLD == "maze" and (z := load(f"{ck}-pairs")) is not None}
    if not read:
        return
    print("\n**The same walk under two instructions that call for different commands** (pairs.py; whole mazes drawn again)\n")
    head("", *read)
    for name in next(iter(read.values())):
        n, mazes, _ = next(iter(read.values()))[name]
        for i, what in enumerate(("both commands right, in %", "the command changes, in %", "goes to what is asked rather than to the other, in points", "its odds move by, in nats")):
            row(f"{name} ({n:,} pairs, {mazes} mazes): {what}", *(cell(v[name][2][i], 1 if i == 3 else 100, i > 1, 3 if i == 3 else 1) for v in read.values()))
    rows = {age: z["rows"] for ck, age in AGES.items() if (z := load(f"{ck}-pairs")) is not None}
    if len(rows) > 1:
        print("\n**What changed from one checkpoint to the next,** on the same pairs, in points\n")
        head("", *(f"{a} to {b}" for a, b in zip(rows, list(rows)[1:])))
        grew = [P.pairs(rows[b], rows[a]) for a, b in zip(rows, list(rows)[1:])]
        for name in grew[0]:
            for i, what in ((0, "both commands right"), (2, "goes to what is asked rather than to the other")):
                row(f"{name}: {what}", *(cell(g[name][2][i], 100, True) for g in grew))
    read = {age: C.pairs(p) for ck, age in AGES.items() if (p := OUT / f"maze-{ck}-codex.npz").exists()}
    if read:
        n, mazes = next(iter(read.values()))[:2]
        print(f"\n**The same, on Codex's {n} pairs in {mazes} mazes** (codex_pairs.py; December's motor as Codex measured it, `historical_motor.json`)\n")
        old = json.loads((C.REVIEW / "historical_motor.json").read_text())["all"]["old"]
        head("", *read, "December's motor")
        row("both commands right", *(f"{v[2]}: {cell(v[4], 100)} %" for v in read.values()), f"{old['n_both']}: {cell(old['both'], 100)} %")
        row("the command changes", *(v[3] for v in read.values()), round(n * old["switched"][0]))
        row("goes to what is asked rather than to the other, in points", *(cell(v[5], 100, True) for v in read.values()), cell(old["net"], 100, True))
        row("one question's attention follows what is asked, in points", *(cell(v[6], 100, True) for v in read.values()), cell(old["target_lead"], 100, True))


def heart():
    """Does the motor know its walks by heart? (by_heart.py) The mazes it learned from beside the exam's, both under instructions drawn afresh."""
    for ck, age in AGES.items():
        if (z := load(f"{ck}-heart")) is None:
            continue
        found = H.sets(z["rows"])
        print(f"\n**The mazes it learned from, beside those that it never met, after {age}.** The same exam on both, under instructions drawn afresh. How often it does what is best, in %, and what another maze's "
              "memories cost it, in points; and how far apart the two are\n")
        head("", *(f"{what}: {x}" for what in ("right", "another maze's memories cost") for x in ("learned from", "never met", "apart")))
        for name, (known, new, apart) in found.items():
            row(f"{name} ({known[0]:,} and {new[0]:,} moments; {known[1]} and {new[1]} mazes)", *(cell(v, 100, sign) for i in (0, 1) for v, sign in ((known[2][i], i > 0), (new[2][i], i > 0), (apart[i], True))))


def habit():
    """What memory gives the motor (seen after the readings): does it tell it to keep going? How often it repeats the last command, and is right, where that is best and where it isn't."""
    for ck, age in AGES.items():
        r, names = exam(ck)
        if r is None:
            continue
        n, last, every = len(names), np.full(len(r), -1), games()
        for i in np.unique(r[:, 0]).astype(int):                         # the command before each frame (a life's first frame has none)
            on = r[:, 0] == i
            last[on] = np.concatenate([np.r_[-1, D.episode_fields(e)["actions_taken"].numpy()] for e in every[i]])[r[on, 1].astype(int)]
        ok = (last >= 0) & (r[:, 2] < 2) & ~(sleeping(r) if WORLD == "craftax" else np.zeros(len(r), bool))
        print(f"\n**The motor's habit, after {age}** (seen after the readings{'; awake only' if WORLD == 'craftax' else ''}). In %: how often it repeats the last command; and how often it does what is best, where that is to repeat it, and where it is something else\n")
        groups = [(need, ok & (r[:, 2] == k)) for k, need in enumerate(E.NEEDS[:2])]
        head("", *(f"{need}: {what}" for need, q in groups for what in ("it repeats", f"right, best is to repeat ({(q & (r[:, 3] == last)).sum():,})", f"right, best is another ({(q & (r[:, 3] != last)).sum():,})")))
        row("what is best", *(x for _, q in groups for x in (f"{100 * (r[q, 3] == last[q]).mean():.1f}", "", "")))
        for name in ("own", "another world's", "none", "last 64 steps"):
            a = r[:, 4 + n + names.index(name)]
            row({"own": "as it is"}.get(name, name), *(cell(E.drawn(v[on].astype(float), r[on, 0]), 100) for _, q in groups
                                                       for v, on in ((a == last, q), (a == r[:, 3], q & (r[:, 3] == last)), (a == r[:, 3], q & (r[:, 3] != last)))))


def sleeping(r):
    """Craftax: whether the player sleeps at each of the exam's moments, by the simulator."""
    every, out, kept = games(), np.zeros(len(r), bool), {}
    for i in np.unique(r[:, 0]).astype(int):
        g = every[i][0].shard
        if g not in kept:
            with np.load(J.TR.ROOT / every[i][0].store / f"labels/batch-{g:06d}.npz") as z:
                kept[g] = np.r_[0, np.cumsum(z["ep_T"] + 1)], z["s_sleep"]
        first, sleep = kept[g]
        out[r[:, 0] == i] = np.concatenate([sleep[first[e.slot]:first[e.slot + 1]] for e in every[i]])[r[r[:, 0] == i, 1].astype(int)]
    return out


def shares():
    """What each asker leans on, beside what it began with."""
    read = {ck: load(f"{ck}-motor") for ck in AGES}
    read = {ck: json.loads(str(z["lean"])) for ck, z in read.items() if z is not None}
    if not read:
        return
    began = start()
    print("\n**What each asker's questions lean on,** in % of a question: at the start, " + ", ".join(f"after {AGES[ck]}" for ck in read) + "\n")
    names = list(began["motor"])
    head("Asker", *names, "sharpness", "recency")
    for who in MO.ASKERS:
        row(f"{NAMES[who]}: start", *(f"{began[who][n]:.0f}" if n in began[who] else "" for n in names), "", "")
        for ck, l in read.items():
            row(f"{NAMES[who]}: after {AGES[ck]}", *(f"{100 * l[who][n]:.0f}" if n in l[who] else "" for n in names), f"{l[who]['sharpness']:.1f}", f"{l[who]['recency']:.2f}")


def start():
    """The shares that the questions began with, once every organ has joined: drawn again from the run's seeds, on the CPU."""
    ck = torch.load(LOG / "ckpt_01.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    f = (model := M.M0(cfg)).denoiser.place.fields
    f.on[:len(f.moments)] = True
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg["memory"]["asking"]["seed"] + 1)
        motor = MO.Motor(cfg, sum(f.moments.values()))
    asks = dict(zip(MO.ASKERS, ([model.denoiser.place.question], [model.belief.recollection.question], [a.question for a in motor.asks.values()])))
    out = {}
    for who, qs in asks.items():
        there = torch.cat([f.there(), f.on.new_ones(5)])[len(f.things) * f.views if who == "mamba" else 0:][:qs[0].P]
        s = torch.cat([q.lean0.detach().masked_fill(~there, -torch.inf).softmax(-1).flatten(0, 1) for q in qs]).mean(0)
        out[who] = {n: 100 * float(s[i].sum()) for n, i in E.groups(f, who).items()}
    return out


def blank():
    """Claim 3, Mamba."""
    z = load("02-blank")
    if z is None:
        return
    r, names = z["rows"], [str(n) for n in z["names"]]
    print(f"\n**Claim 3, Mamba, after a fifth.** What it costs its forecasts to have fields of its past left blank, in thousandths of a nat per step ({len(np.unique(r[:, 0]))} held-out worlds)\n")
    head("", *(f"{what}, {when}" for what in ("next reward", "life's end") for when in ("early", "late")))
    for m, n in enumerate(names):
        if m:
            row(n, *(cell(E.drawn((r[:, 4 + k] - r[:, 4 + 2 * m + k])[on], r[on, 0]), 1000, True) for k in range(2) for on in spans(r)))


def spans(r):
    late = 1265 if r[:, 1].max() > 2000 else r[:, 1].max() / 2
    return r[:, 1] < late, r[:, 1] >= late


def rules():
    """Claim 5."""
    for ck, age in AGES.items():
        a, b = load(f"{ck}-rewards"), load(f"{ck}-rewards-today")
        if a is None or b is None:
            continue
        r, b, names = a["rows"], b["rows"], [str(n) for n in a["names"]]
        assert np.array_equal(r[:, :3], b[:, :3]), "not the same steps"
        print(f"\n**Claim 5, after {age}.** Mamba's loss, in thousandths of a nat per step ({len(np.unique(r[:, 0]))} held-out worlds); above zero: worse than today's agent, or a cost\n")
        head("", "new", "today's", "new − today's", *("asking " + {"none": "nothing", "another world's": "another world's past"}[n] for n in names[1:]))
        for k, what in enumerate(("next reward", "life's end")):
            for when, on in zip(("early", "late"), spans(r)):
                own, ids = -r[on, 4 + k], r[on, 0]
                row(f"{what}, {when}", *(f"{1000 * v.mean():.1f}" for v in (own, -b[on, 4 + k])), cell(E.drawn(own + b[on, 4 + k], ids), 1000, True),
                    *(cell(E.drawn(-r[on, 4 + 2 * m + k] - own, ids), 1000, True) for m in range(1, len(names))))
        edges = (0, 64, 256, 512, 1024, 1536, 2048, 10 ** 6)             # (in its first 64 steps a world has no past to ask)
        for lo, hi in zip(edges, edges[1:]):
            on = (r[:, 1] >= lo) & (r[:, 1] < hi)
            if on.sum() > 1000:
                own, ids = -r[on, 4], r[on, 0]
                row(f"next reward, step {lo} " + (f"to {hi}" if hi < 10 ** 6 else "on"), *(f"{1000 * v.mean():.1f}" for v in (own, -b[on, 4])), cell(E.drawn(own + b[on, 4], ids), 1000, True),
                    *(cell(E.drawn(-r[on, 4 + 2 * m] - own, ids), 1000, True) for m in range(1, len(names))))


def asleep():
    """Claim 5 taken apart (seen after the readings), Craftax: what does its past tell Mamba? Nearly all of it is about sleep: an event (waking pays once in a life: has it already?) and a
    rule (how fast one tires in this world)."""
    for name, age in (("01-rewards", AGES["01"]), ("02-rewards", AGES["02"]), ("02-blank", AGES["02"])) if WORLD == "craftax" else ():
        z = load(name)
        if z is None:
            continue
        r, names = z["rows"], [str(n) for n in z["names"]]
        i, t, own, lives = r[:, 0].astype(int), r[:, 1].astype(int), -r[:, 4], {}
        for j in np.unique(i):
            lives[j] = life_of(j)
        half = 72                                                        # (judge.foresee: the borrowed world is the other half's)
        for j in list(lives):
            lives.setdefault((j + half) % (2 * half), life_of((j + half) % (2 * half)))
        at = lambda k: np.array([lives[a][k][b] for a, b in zip(i, t)])
        sleep, had, act, near = (at(k) for k in ("asleep", "woken", "command", "danger"))
        paid, tires = sleep & ~had & (r[:, 2] > .5), np.array([lives[a]["tires"] for a in i])
        theirs = np.array([lives[(a + half) % (2 * half)]["woken"][min(b // 64 * 64, len(lives[(a + half) % (2 * half)]["woken"]) - 1)] for a, b in zip(i, t)])    # (its memories end where the block of 64 begins)
        cost = lambda c, on, times=1000, digits=1: cell(E.drawn((-r[on, 4 + 2 * c] - own[on]), i[on]), times, True, digits) if on.sum() > 9 else ""
        late, cols = r[:, 1] >= 1265, range(1, len(names))
        title = {"none": "asking nothing", "another world's": "another world's past"}
        print(f"\n**Claim 5 taken apart, after {age}** (seen after the readings). What it costs the forecast of the next reward to ask something else, or with fields left blank\n")
        head("Thousandths of a nat per such step", "steps", *(title.get(names[c], names[c]) for c in cols))
        for what, on in (("asleep, late in a world", sleep), ("something that hits within 2 steps", near & ~sleep), ("doing, placing or making", (act >= 5) & ~near & ~sleep), ("walking or waiting", (act < 5) & ~near & ~sleep)):
            row(what, f"{(on & late).sum():,}", *(cost(c, on & late) for c in cols))
        nights = at("nights")
        for x in np.unique(tires):
            for what, on in (("all", nights >= 0), ("no earlier life has woken there", nights == 0), ("1 or 2 have", (nights > 0) & (nights < 3)), ("3 or more have", nights > 2)):
                on = on & sleep & ~had & (tires == x)
                row(f"a life's first sleep, where one tires every {x:.0f} steps{' (as usual)' if x == 30 else ''}: {what}", f"{on.sum():,} in {len(np.unique(i[on]))} worlds", *(cost(c, on) for c in cols))
        print()
        head("Nats, at a waking that pays (once in a life)", "times", *(title.get(names[c], names[c]) for c in cols))
        for what, on in (("all", paid), ("the borrowed world's player has already been paid in its present life", paid & theirs), ("it hasn't", paid & ~theirs)) if "another world's" in names else (("all", paid),):
            row(what, f"{on.sum()}", *(cost(c, on, 1, 2) for c in cols))


def life_of(j, kept={}):
    """One held-out Craftax world, frame by frame, by the simulator: before each frame, was the player asleep, did something that hits stand within 2 steps, what was commanded; has waking
    already paid in this life, and in how many lives of this world; and how many steps awake cost one point of energy."""
    world = games()[j]
    if world[0].shard not in kept:
        kept[world[0].shard] = dict(np.load(J.TR.ROOT / world[0].store / f"labels/batch-{world[0].shard:06d}.npz"))
    z, out = kept[world[0].shard], []
    frame, step = np.r_[0, np.cumsum(z["ep_T"] + 1)], np.r_[0, np.cumsum(z["ep_T"])]
    for e in world:
        a, b, c = frame[e.slot], frame[e.slot + 1], slice(step[e.slot], step[e.slot + 1])
        was = np.r_[a, np.arange(a, b - 1)]
        far = np.stack([np.where(z[f"s_{m}_m"][was], np.abs(z[f"s_{m}_p"][was] - z["s_pos"][was][:, None]).max(-1), 99).min(1) for m in ("zombies", "skeletons", "arrows")]).min(0)
        wake = z["s_sleep"][was] & (np.r_[0, z["t_reward"][c]] > .5)
        out.append((z["s_sleep"][was], far <= 2, np.r_[-1, z["t_action"][c]], np.cumsum(wake) - wake > 0, wake))
    out = dict(zip(("asleep", "danger", "command", "woken", "nights"), (np.concatenate(x) for x in zip(*out))))
    out["nights"] = np.cumsum(out["nights"]) - out["nights"]
    return dict(out, tires=float(z["ep_laws"][world[0].slot][z["laws"].tolist().index("fatigue_period")]))


def friction(block=8, draws=4000):
    """Claim 4."""
    log = LOG / "log.jsonl"
    rows = [l for l in map(json.loads, open(log)) if "key_met" in l]
    r = np.array([list(l["key_met"].values()) for l in rows]).sum(1)                         # [readings, askers, askers]
    print(f"\n**Claim 4, updates {rows[0]['update']} to {rows[-1]['update']}.** Of what an asker's own steps on the shared key gain it, how much another's steps undo, in % (less than nothing: they help)\n")
    head("Whose gain", *("undone by " + NAMES[w] for w in MO.ASKERS), "how hard it pulls (root of its own gain)")
    b = np.array([r[i:i + block].sum(0) for i in range(0, len(r), block)])
    s = b[np.random.default_rng(0).integers(len(b), size=(draws, len(b)))].sum(1)
    for i, who in enumerate(MO.ASKERS):
        own = r[:, i, i].sum()
        show = lambda j: "" if j == i else "no gain of its own" if own <= 0 else cell((-100 * r[:, i, j].sum() / own, *np.percentile(-100 * s[:, i, j] / s[:, i, i], [2.5, 97.5])))
        row(NAMES[who], *(show(j) for j in range(3)), f"{np.sqrt(max(own, 0)):.2g}")


def how():
    for ck, age in AGES.items():
        hows(ck, age)


def hows(ck, age):
    """How each asker asks at a checkpoint (anatomy.py): what each change costs it, in its own measure; and how its questions spread over the memories."""
    den, mam, mot = (load(f"{ck}-how-{w}") for w in MO.ASKERS)
    r, answers = exam(ck)
    if None in (den, mam, mot) or r is None:
        return
    lean = json.loads(str(load(f"{ck}-motor")["lean"]))
    names = {w: [str(n) for n in z["names"]] for w, z in zip(MO.ASKERS, (den, mam, mot))}
    rng, far = np.random.default_rng(0), [k for k in E.FAR if (den["rows"][:, 2] == k).sum() > 50]

    def drawing(c, kinds=far):
        """The denoiser: by how many % its error on remembered places grows, each kind counting the same."""
        x = den["rows"]
        sums = np.stack([[np.bincount(x[x[:, 2] == k, 0].astype(int), x[x[:, 2] == k, 3 + j], 200) for j in (0, names["denoiser"].index(c))] for k in kinds])                # [kinds, 2, worlds]
        on = np.flatnonzero(sums.sum((0, 1)))
        of = lambda y: 100 * (np.exp(np.log(y[:, 1] / y[:, 0]).mean(0)) - 1)
        i = on[rng.integers(len(on), size=(4000, len(on)))]
        return of(sums[..., on].sum(-1)), *np.percentile(of(sums[..., i].sum(-1)), [2.5, 97.5])

    def foreseeing(c):
        """Mamba: thousandths of a nat per step, next reward, late in a world."""
        x = mam["rows"]
        late = x[:, 1] >= (1265 if WORLD == "craftax" else x[:, 1].max() / 2)
        return tuple(1000 * v for v in E.drawn((x[:, 3] - x[:, 3 + names["mamba"].index(c)])[late], x[late, 0]))

    awake = r[~sleeping(r)] if WORLD == "craftax" else r

    def doing(c, need=None):
        """The motor: points lost in how often it does what is best (what the fields are worth: from the exam)."""
        x, n = (awake, answers) if c in answers else (graded(mot["rows"]), names["motor"])
        x = x if c in answers or WORLD == "maze" else x[~sleeping(x)]
        x, n0, j = x[x[:, 2] < 2 if need is None else x[:, 2] == need], 4 + len(n), n.index(c)
        return tuple(100 * v for v in E.drawn((x[:, n0] == x[:, 3]).astype(float) - (x[:, n0 + j] == x[:, 3]), x[:, 0]))
    show = lambda v, d=1: f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"
    print(f"\n**Each asker, field by field, after {age}.** What its questions lean on, in %; and what it costs when that field counts for nothing in them: the denoiser, % more error on remembered places; "
          "Mamba, thousandths of a nat per step of its forecast of the next reward, late in a world; the motor, points in how often it does what is best\n")
    head("Field", "denoiser leans", "without it", "Mamba leans", "without it", "motor leans", "without it")
    for f in lean["motor"]:
        if f not in ("sharpness", "recency"):
            row(f, *(x for w, cost in (("denoiser", drawing), ("mamba", foreseeing), ("motor", doing)) for x in ((f"{100 * lean[w][f]:.0f}", show(cost(f"without {f}"))) if f in lean[w] else ("", ""))))
    changes = ("no recency", "best only", "sharper", "softer", "first key", "seen only", "felt only", *(f"without round {i}" for i in range(1, 5)), "chain cut")
    print(f"\n**Focus, depth and the key, after {age}.** The same costs. Best only: each question takes the memory it likes best; sharper, softer: its choice four times; first key: the shared views as they were before any "
          "training; seen, felt only: its questions may use only what is seen (looks and light), or only the rest; without a round: its answers withheld; chain cut: every question formed before any answer is heard\n")
    kinds = [J.KINDS[k] for k in far]
    head("", *(f"denoiser: {k}" for k in kinds), "Mamba", *(f"motor: {n}" for n in E.NEEDS[:2]))
    for c in changes:
        row(c, *(show(drawing(c, [k])) if c in names["denoiser"] else "" for k in far), show(foreseeing(c)) if c in names["mamba"] else "", *(show(doing(c, k)) if c in names["motor"] else "" for k in range(2)))
    print(f"\n**How a question spreads, after {age}.** How many memories it blends (the exponential of its entropy), the weight of the best one, of \"nothing\"; and how many different ones are the best of some question\n")
    head("Asker", "memories within reach", "blended by a question", "the best one's weight", "nothing", "different ones brought back, of how many questions")
    gm = lambda x: np.exp(np.log(np.maximum(x, 1e-9)).mean(0))
    a = den["looks"][den["looks"][:, 4] > 0, 1:]
    row("the denoiser, a spot", f"{a[:, 3].mean():.0f} sightings", f"{gm(a[:, 0]):.0f}", f"{100 * a[:, 1].mean():.0f}%", f"{100 * a[:, 2].mean():.0f}%", f"{a[:, 4].mean():.1f} of 16")
    b = mam["looks"][:, 1:]
    for h in range(4):
        row(f"Mamba, question {h + 1}", f"{b[:, 12].mean():.0f} moments", f"{gm(b[:, h]):.0f}", f"{100 * b[:, 4 + h].mean():.0f}%", f"{100 * b[:, 8 + h].mean():.0f}%", f"{b[:, 13].mean():.1f} of 4" if h == 0 else "")
    c = mot["looks"][:, 1:]
    for i in range(4):
        row(f"the motor, round {i + 1}", f"{c[:, 16].mean():.0f} drawn", f"{gm(c[:, 4 * i]):.0f}, from {gm(c[:, 4 * i + 3]):.0f} moments", f"{100 * c[:, 4 * i + 1].mean():.0f}%", f"{100 * c[:, 4 * i + 2].mean():.0f}%", f"{c[:, 17].mean():.0f} of 128" if i == 0 else "")
    print(f"\n**What training made of the shared key, after {age}.** For each field, how the likenesses between 1,000 stored codes under today's key go with those under the untrained one (1: the same): "
          + ", ".join(f"{n} {v:.2f}" for n, v in json.loads(str(den["first"])).items()))


if __name__ == "__main__":
    print(f"# {'Craftax' if WORLD == 'craftax' else 'The mazes'}: the readings\n\nMade by `results.py` from what the judges saved; 95% intervals, whole worlds drawn again.")
    for f in (places, motor, paid, told, heart, habit, shares, how, blank, friction, rules, asleep):
        f()
    found = [l for a in ("motor", "world") if (p := OUT / f"{WORLD}-02-search-{a}.txt").exists() for l in p.read_text().splitlines() if l.startswith("the ")]
    if found:
        print("\n**Claim 2, the search for better weights,** after a fifth (as printed by `exam.py`)\n\n```\n" + "\n".join(found) + "\n```")
