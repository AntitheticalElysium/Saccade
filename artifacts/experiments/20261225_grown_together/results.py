"""The night's readings in tables, from what the judges saved: nothing is read from the agents here.

    CUDA_VISIBLE_DEVICES= NEW=1 ./run.sh craftax|maze results.py [FOLDER] > readings-WORLD.md
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

import exam as E, judge as J
from saccade import data as D, model as M, motor as MO

WORLD = next(a for a in ("craftax", "maze") if a in str(Path(M.__file__)))
OUT = Path(next(iter(sys.argv[1:]), E.RUNS / "20261225_grown_together"))
LOG = J.TR.ROOT / f"artifacts/saccade_asking_{WORLD}/p1_world1"
AGES = {"01": "a tenth", "02": "a fifth"}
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


def places():
    """Claim 1."""
    for ck, age in AGES.items():
        a, b = load(f"{ck}-places"), load(f"{ck}-places-today")
        if a is None or b is None:
            continue
        assert np.array_equal(a["rows"][:, :3], b["rows"][:, :3]), "not the same cells"
        print(f"\n**Claim 1, after {age} of the training.** Error of the pictures it redraws, the new agent's over today's; and how many times larger each agent's error is without its memory\n")
        head("Cells", "How many", "New / today's, with memory", "the same, without", "Without memory: new", "today's", "New / today's, drawn from pure noise")
        for k, name in enumerate(J.KINDS):
            n = J.pull(a, k, 3)[1]
            if n.sum() < 50:
                continue
            r = lambda x, c, y, d: cell(J.ratio(J.pull(x, k, c)[0], J.pull(y, k, d)[0]), digits=3 if x is not y else 2)
            row(name, f"{n.sum():,}", r(a, 3, b, 3), r(a, 4, b, 4), r(a, 4, a, 3) + "×", r(b, 4, b, 3) + "×", r(a, 5, b, 5))


def motor():
    """Claims 2 and 3."""
    for ck, age in AGES.items():
        z = load(f"{ck}-motor")
        if z is None:
            continue
        r, names = z["rows"], [str(n) for n in z["names"]]
        n, asleep = len(names), sleeping(r) if WORLD == "craftax" else None
        for which, on in (("", np.ones(len(r), bool)),) + ((" Awake only: the game ignores what a sleeper commands, so what is best there means nothing (seen after the readings).", ~asleep),) * (asleep is not None):
            print(f"\n**Claims 2 and 3, the motor, after {age}.**{which} How often it does what is best, in %, and the points it loses when something is taken from it ({len(np.unique(r[:, 0]))} held-out worlds)\n")
            groups = [r[on & (r[:, 2] == k)] for k in range(2)]
            head("", *(f"{name} ({len(q):,} moments)" for name, q in zip(E.NEEDS, groups)), *(f"{name}, in nats" for name in E.NEEDS[:2]))
            right = [(q[:, 4 + n:] == q[:, 3:4]).astype(float) for q in groups]
            row("as it is", *(cell(E.drawn(x[:, 0], q[:, 0]), 100) for x, q in zip(right, groups)), *(f"{-q[:, 4].mean():.3f}" for q in groups))
            for c in range(1, n):
                row(names[c], *(cell(E.drawn(x[:, 0] - x[:, c], q[:, 0]), 100, True) for x, q in zip(right, groups)), *(cell(E.drawn(q[:, 4] - q[:, 4 + c], q[:, 0]), 1, True, 3) for q in groups))


def habit():
    """What memory gives the motor (seen after the readings): does it tell it to keep going? How often it repeats the last command, and is right, where that is best and where it isn't."""
    for ck, age in AGES.items():
        z = load(f"{ck}-motor")
        if z is None:
            continue
        r, names, every = z["rows"], [str(n) for n in z["names"]], games()
        n, last = len(names), np.full(len(r), -1)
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


def games():
    """The exam's held-out worlds, each a list of its lives."""
    return E.games(torch.load(LOG / "ckpt_01.pt", weights_only=False, map_location="cpu", mmap=True)["cfg"])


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


if __name__ == "__main__":
    print(f"# {'Craftax' if WORLD == 'craftax' else 'The mazes'}: the readings\n\nMade by `results.py` from what the judges saved; 95% intervals, whole worlds drawn again.")
    for f in (places, motor, habit, shares, blank, friction, rules):
        f()
    for n in ("02-search",):
        if (p := OUT / f"{WORLD}-{n}.txt").exists():
            print("\n**Claim 2, the search for better weights** (as printed by `exam.py`)\n\n```\n" + "\n".join(l for l in p.read_text().splitlines() if l.startswith("the ")) + "\n```")
