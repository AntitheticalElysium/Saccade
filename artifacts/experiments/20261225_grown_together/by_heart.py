"""Does the motor learn its walks by heart? From update 2,500 on it meets the same recorded walks again, under other instructions; whoever knows a walk by heart needn't recall anything. Large mazes
that it learned from, beside the exam's (exam.py), which nobody learned from: both under instructions drawn afresh, lived and read in the same way.

    NEW=1 ./run.sh maze by_heart.py CHECKPOINT OUT.npz [WORLDS PER SET]
    NEW=1 ./run.sh maze by_heart.py table OUT.npz

What each outcome says (written before the readings, on the night of 26 December):
    right more often on the walks it learned from, and loses less there with another maze's memories     it knows them by heart, and needn't recall
    right more often there, and loses more                                                               it recalls there too, but better than in a maze it has never met: its way of asking
                                                                                                         fits the walks it practised on, and carries over only in part
    the same on both                                                                                     neither; its lessons rose faster than its exam for another reason (half of them are small mazes)
"""
import sys

import numpy as np
import torch

import exam as E, judge as J, pairs as P
from saccade import data as D, train as TR, watch as WA

SETS = ("mazes it learned from", "held out")
COLUMNS = ["set", "world", "t", "best", "noticed", "unseen", "paid", "own", "another maze's", "none"]


@torch.no_grad()
def main(path, out, few=48):
    model, cfg, w = E.load(path)
    held, learned = E.games(cfg), [[e] for e in D.load_split(cfg)["train"] if D.episode_fields(e)["size"] == 15]
    rows, live, few = [], E.lived, int(few)
    E.needs = lambda world, goal: (None, None)                           # (what is best is read below, from the teacher who gave the lessons)
    with TR.autocast(J.DEV, cfg):
        for n, every in enumerate((learned, held)):
            E.games = lambda cfg, every=every: every
            asked = {}

            def lived(model, cfg, world, i):
                s = WA.Lessons(world, 1, 0, i + 2 * P.OTHER, None)       # instructions that it never had on this walk, drawn as exam.lived draws them
                v = s.visits[s.cur[0][1]]
                asked[i] = np.asarray(v["goal"]), np.asarray(v["reward"])
                return live(model, cfg, world, i + 2 * P.OTHER)
            E.lived = lived
            for i, world, life, store, lane, begin, *_ in E.walk(model, cfg, w, few):
                assert np.array_equal(life["goal"], asked[i][0])
                for a in map(int, begin):
                    win, t = E.Window(model, cfg, life, store, lane, a), np.arange(a + E.SKIP, a + E.S)
                    does = [E.answer(w, win, **k)[E.SKIP:].argmax(-1).cpu().numpy() for k in ({}, dict(lane=1 - lane), dict(reach=lambda s, l, r, c, ok: torch.zeros_like(ok)))]
                    rows.append(np.stack([np.full(len(t), n), np.full(len(t), i), t, *P.told(world, *asked[i], t), *does], 1).astype(np.float32))
    np.savez_compressed(out, rows=np.concatenate(rows), names=COLUMNS)
    table(out)


def sets(r, draws=4000):
    """{which moments: [the mazes it learned from, the held-out ones], each: how many moments, in how many mazes, (how often it does what is best, what another maze's memories cost it, what having
    none does); then how far apart the two are in each of the three}. With intervals: whole mazes drawn again, each set on its own."""
    c = {n: r[:, i] for i, n in enumerate(COLUMNS)}
    far, lesson, out, rng = (c["noticed"] > 0) & (c["unseen"] >= 65), c["best"] < WA.MAZE_LOST, {}, np.random.default_rng(0)
    for name, on in (("all its lessons", lesson), ("the thing in view", lesson & (c["unseen"] == 0)), ("unseen, never paid", lesson & far & (c["paid"] == 0)), ("unseen, has paid before", lesson & far & (c["paid"] > 0))):
        both, means = [], []
        for n in range(len(SETS)):
            q = on & (c["set"] == n)
            right = [(c[k] == c["best"])[q] * 1. for k in COLUMNS[-3:]]
            v, g = np.stack([right[0], right[0] - right[1], right[0] - right[2]]), c["world"][q]
            mazes = np.unique(g)
            sums = np.stack([np.append(v[:, g == m].sum(1), (g == m).sum()) for m in mazes], 1) if len(mazes) else np.zeros((4, 1))
            pick = rng.integers(sums.shape[1], size=(draws, sums.shape[1]))
            means.append((sums[:3].sum(1) / max(sums[3].sum(), 1), sums[:3][:, pick].sum(-1) / np.maximum(sums[3][pick].sum(-1), 1)))
            both.append((int(q.sum()), len(mazes), [E.drawn(x, g) for x in v] if len(mazes) else None))
        if min(b[0] for b in both) > 50:
            out[name] = *both, [(a - b, *np.percentile(x - y, [2.5, 97.5])) for a, b, x, y in zip(means[0][0], means[1][0], means[0][1], means[1][1])]
    return out


def table(path):
    print(f"{path}: how often it does what is best, in %; and what another maze's memories, or none, cost it, in points; whole mazes drawn again")
    show = lambda v: "{:.1f} [{:.1f}, {:.1f}]".format(*(100 * x for x in v))
    for name, (*both, apart) in sets(np.load(path)["rows"]).items():
        for which, (n, mazes, v) in zip(SETS, both):
            print(f"  {name}, {which} ({n:,} moments, {mazes} mazes): right {show(v[0])}; another maze's memories {show(v[1])}; none {show(v[2])}")
        print(f"  {name}, how far apart: right {show(apart[0])}; another maze's memories {show(apart[1])}; none {show(apart[2])}")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x not in ("craftax", "maze")]
    table(args[1]) if args[0] == "table" else main(*args)
