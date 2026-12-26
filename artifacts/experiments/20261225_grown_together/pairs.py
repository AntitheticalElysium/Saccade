"""Does the motor do as it is told? A recorded walk is lived twice, under two streams of instructions drawn by the game's own rule: the same pictures, places, commands and looks, and the same
memories drawn; only what is asked, and what that pays, differs. Read where the two things asked for call for different commands. After Codex's test (../20261226_memory_review/CONSISTENT.md),
which had 386 such moments in 10 mazes.

    NEW=1 ./run.sh maze pairs.py CHECKPOINT OUT.npz [WORLDS]
    NEW=1 ./run.sh maze pairs.py table OUT.npz

    hidden      both things have been noticed, and out of view for 65 steps or more: only memory can tell where they are
    in view     one of them is in view, the other is hidden so (a control: here the test can be passed without a memory, for one of the two)
"""
import sys, time

import numpy as np
import torch

import exam as E, judge as J
from saccade import train as TR, watch as WA

OTHER = 1000                                                             # the second stream of instructions of world i: drawn as that of a world i + 1,000 would be
COLUMNS = ["world", "t", "goal a", "goal b", "best a", "best b", "noticed a", "noticed b", "unseen a", "unseen b", "paid a", "paid b", "does a", "does b", "log odds under a", "log odds under b"]


def told(world, goal, reward, t):
    """What is so of the thing asked for at the frames t: the teacher's command for it, whether it has been noticed, for how long it has been out of view (0: in view; -1: never seen), and
    whether going for it has already paid."""
    f, u = WA.facts()[world[0].key], np.minimum(t, world[0].T - 1)
    seen = f["shown"].numpy() > 0
    last = np.maximum.accumulate(np.where(seen, np.arange(len(seen))[:, None], -1), 0)[u, goal[t]]
    pays = [(k, goal[k - 1]) for k in np.flatnonzero(reward > 0)]
    return (f["teach"].numpy()[u, goal[t]].astype(int), f["noticed"].numpy()[u, goal[t]] > 0, np.where(last >= 0, u - last, -1), np.array([any(k <= a and g == goal[a] for k, g in pays) for a in t]))


def streams(world, i):
    """The two streams of instructions of world i, and what they pay (exam.lived draws the same)."""
    out = []
    for n in (i, i + OTHER):
        s = WA.Lessons(world, 1, 0, n, None)
        v = s.visits[s.cur[0][1]]
        out.append((np.asarray(v["goal"]), np.asarray(v["reward"])))
    return out


def windows(i, L):
    """The exam's own (exam.walk)."""
    return np.sort(np.random.default_rng([3, int(i)]).choice(np.arange(3, L // E.S), min(E.CHUNKS, L // E.S - 3), replace=False)) * E.S


@torch.no_grad()
def main(path, out, few=None):
    model, cfg, w = E.load(path)
    every, rows, tic = E.games(cfg), [], time.time()
    pick = np.linspace(0, len(every) - 1, min(int(few or len(every)), len(every))).astype(int)
    with TR.autocast(J.DEV, cfg):
        for i in map(int, pick):
            world, asked = every[i], streams(every[i], i)
            lives = [E.lived(model, cfg, world, n) for n in (i, i + OTHER)]
            assert all(np.array_equal(life["goal"], goal) for (life, _), (goal, _) in zip(lives, asked))
            store = E.lanes(model.denoiser.place, [s for _, s in lives])
            store.rekey(w.fields, store.world.shape[1])
            for a in map(int, windows(i, lives[0][0]["c"]["first"].shape[1])):
                said = [E.answer(w, E.Window(model, cfg, life, store, lane, a)).float().log_softmax(-1)[E.SKIP:].cpu().numpy() for lane, (life, _) in enumerate(lives)]
                t = np.arange(a + E.SKIP, a + E.S)
                (ba, na, ua, pa), (bb, nb, ub, pb) = (told(world, *x, t) for x in asked)
                odds = [x[np.arange(len(t)), np.minimum(ba, 5)] - x[np.arange(len(t)), np.minimum(bb, 5)] for x in said]
                rows.append(np.stack([np.full(len(t), i), t, asked[0][0][t], asked[1][0][t], ba, bb, na, nb, ua, ub, pa, pb, said[0].argmax(-1), said[1].argmax(-1), *odds], 1).astype(np.float32))
            print(f"world {i}, {time.time() - tic:.0f} s", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), names=COLUMNS)
    table(out)


def pairs(r, before=None):
    """{which pairs: how many, in how many mazes, and with their intervals: both commands right; the command changes; it goes to what is asked rather than to the other; its odds move by}.
    With another checkpoint's answers to the same pairs (before): how much each has changed since."""
    def does(r):
        c = {n: r[:, i] for i, n in enumerate(COLUMNS)}
        a, b = c["does a"] == c["best a"], c["does b"] == c["best b"]
        return (a & b, c["does a"] != c["does b"], .5 * ((a * 1. + b) - ((c["does a"] == c["best b"]) * 1. + (c["does b"] == c["best a"]))), (c["log odds under a"] - c["log odds under b"]) / 2)
    c = {n: r[:, i] for i, n in enumerate(COLUMNS)}
    differ = (c["goal a"] != c["goal b"]) & (c["best a"] < WA.MAZE_LOST) & (c["best b"] < WA.MAZE_LOST) & (c["best a"] != c["best b"]) & (c["noticed a"] > 0) & (c["noticed b"] > 0)
    far = [c[f"unseen {x}"] >= 65 for x in "ab"]
    found, out = [x.astype(float) for x in does(r)], {}
    if before is not None:
        found = [x - y for x, y in zip(found, does(before))]
    for name, q in (("both hidden", far[0] & far[1]), ("both hidden, neither has paid", far[0] & far[1] & (c["paid a"] + c["paid b"] == 0)), ("both hidden, one has paid", far[0] & far[1] & (c["paid a"] + c["paid b"] == 1)), ("both hidden, both have paid", far[0] & far[1] & (c["paid a"] + c["paid b"] == 2)),
                    ("one in view, the other hidden", (c["unseen a"] == 0) & far[1] | (c["unseen b"] == 0) & far[0])):
        q = q & differ
        if q.sum() >= 50:
            out[name] = int(q.sum()), len(np.unique(r[q, 0])), [E.drawn(v[q], r[q, 0]) for v in found]
    return out


def table(path):
    print(f"{path}: the same walk under two instructions that call for different commands; 95% intervals, whole mazes drawn again")
    show = lambda v, times=100, digits=1: "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*(times * x for x in v), d=digits)
    for name, (n, mazes, (both, changes, toward, odds)) in pairs(np.load(path)["rows"]).items():
        print(f"  {name}: {n} pairs in {mazes} mazes. Both right {show(both)} %; the command changes in {show(changes)} %; goes to what is asked rather than to the other {show(toward)} points; "
              f"its odds move by {show(odds, 1, 3)} nats")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x not in ("craftax", "maze")]
    table(args[1]) if args[0] == "table" else main(*args)
