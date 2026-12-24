"""Does a look pay later? The judge's looks were random, so given a place's sightings, whether one of them was glimpsed is chance.
Effect of the first glimpse (any against none) and of each one in number on the error when the place comes back, 65 steps or more later, as a
share of the mean error. Luck: the same estimate under 2,000 redraws of every look. -> later.txt
    python later.py"""
from pathlib import Path

import numpy as np

CACHE, ROOT = Path.home() / ".cache/saccade_runs", Path(__file__).resolve().parents[3]
p = np.load(CACHE / "20261223_maze_judge/panel/dev.npz")
looks = np.load(CACHE / "20261224_looks_pay_later/looks.npz")["looks"]
z = [np.load(CACHE / f"20261224_looks_pay_later/sightings-{i}.npz") for i in range(4)]
row, t, covered, far, now = (np.concatenate([q[k] for q in z]) for k in ("row", "t", "covered", "far", "now"))
ids, first, inv = np.unique(row, return_index=True, return_inverse=True)
N, maze, now, kind, chance = len(ids), p["cell_maze"][row], now[first], p["cell_kind"][ids], covered.mean(1)
near = np.full(N, np.inf)
np.minimum.at(near, inv, far)
n, any_, number = np.bincount(inv), 1 - np.exp(np.bincount(inv, np.log1p(-chance))), np.bincount(inv, chance)    # sightings; expected of a random eye


def glimpses(looks):
    at = looks[maze, t]
    return np.bincount(inv, covered[np.arange(len(at)), (at[:, 0] - 1) * 7 + at[:, 1] - 1], N)


real, rng = glimpses(looks), np.random.default_rng(1)
redrawn = np.stack([glimpses(rng.integers(1, 8, looks.shape)) for _ in range(2000)]).astype(np.int16)
print(f"{N} returns, seen {np.median(n):.0f} times before (median). Glimpsed at least once: {100 * (real > 0).mean():.1f}% (expected of a random eye {100 * any_.mean():.1f}%)")
for a, b in ((1, 4), (5, 8), (9, 16), (17, 32), (33, 9999)):
    w = (n >= a) & (n <= b)
    print(f"  seen {a} to {b} times: {100 * w.mean():.0f}% of returns, a random eye glimpses {100 * any_[w].mean():.0f}% of them")
facts = [np.ones(N), any_, number, np.log(n), now, np.log(near / now), kind == 3, kind == 2]
for ck, name in (("01", "pilot"), ("10", "finished")):
    a = np.load(ROOT / f"artifacts/saccade_ap1_maze/p1_world1/readings_{ck}/answers_dev.npz")
    for key, how in (("recall", "partly noised"), ("recall_drawn", "drawn from pure noise")):
        y = a[key][ids]
        for group, w in (("all", n > 0), ("seen 1 to 8 times", n <= 8)):
            for memory, v, more in (("its own memory", y[:, 0], [y[:, 1], y[:, 3]]), ("no memory", y[:, 1], []), ("another maze's memory", y[:, 3], [])):
                q = np.linalg.qr(np.column_stack([f[w] for f in facts + more]).astype(float))[0]       # what else makes a place hard: precision only
                u, line = v[w] - q @ (q.T @ v[w]), []
                for f, e in ((lambda c: (c > 0).astype(float), any_), (lambda c: c.astype(float), number)):
                    r, R = f(real)[w] - e[w], f(redrawn)[:, w] - e[w]
                    b, luck = r @ u / (r @ r), R @ u / (R * R).sum(1)
                    line.append(f"{100 * b / v[w].mean():+6.1f}% (luck ±{196 * luck.std() / v[w].mean():.1f}, p {(np.abs(luck) >= abs(b)).mean():.3f})")
                print(f"{name:9s}{how:23s}{group:19s}{memory:23s}first glimpse {line[0]}   each glimpse {line[1]}")
