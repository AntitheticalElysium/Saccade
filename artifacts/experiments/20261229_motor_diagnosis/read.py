"""What each change to the motor's commands is worth (steer.py's games), against the plan's marks.

    python read.py SIZE
    python read.py SIZE A B [CHANGE]   # one motor against another in the same mazes ("december", or a folder of OUT: steer.py), both `as it is` or both `drawn`
"""
import json, sys

import numpy as np
import torch

from stuck import OUT, RUNS, spinning, stuck

ORDER = ("as it is", "holds", "holds 2 m", "hidden", "detours", "no detours", "explores")


def games(size, change, folder=OUT):
    out = {}
    for path in folder.glob(f"{change.replace(' ', '_')}-{size}-*.pt"):
        for k, g in enumerate(torch.load(path, weights_only=False), int(path.stem.split("-")[-1])):
            r, a, y, view, xy = g["r"], g["a"], g["word"][:, 0], g["geometry"][:, :12].reshape(-1, 3, 4)[:, 2], g["geometry"][:, -6:-4]
            out[k] = dict(score=r.sum(), spins=spinning(np.unwrap(np.arctan2(view[:, 1], view[:, 0])), xy).mean(), given=(g["p"].argmax(1) != a).mean(), stuck=stuck(a, xy).mean(), spot=np.isin(a, (2, 3)).mean(), like=(g["p"].argmax(1) == y)[y < 6].mean(), late=r[len(r) // 2:].sum())
    return out


def teacher(size):
    """The teacher's own score in these mazes, first those of 24 December."""
    rows = json.loads((RUNS / f"20261224_maze_teacher/score-{size}-0-24.json").read_text()) if size == 9 else []
    for path in sorted(OUT.glob(f"teacher-{size}-*.json"), key=lambda p: int(p.stem.split("-")[-1])):
        rows += json.loads(path.read_text())
    return {k: r[0] for k, r in enumerate(rows)}


def main(size, *motors):
    G = {c: g for c in ORDER if (g := games(size, c))}
    if motors:
        change = motors[2] if len(motors) > 2 else "as it is"
        G = {m: games(size, change, OUT / ("" if m == "december" else m)) for m in motors[:2]}
    base, T = next(iter(G.values())), teacher(size)
    print(f"{size}x{size}, official mazes{f', both motors {change}' if motors else ', one motor'}. 95% intervals over mazes, paired with the first line")
    if len(T) >= len(base):
        print(f"{'its teacher':12s} {np.mean([T[k] for k in base]):5.1f}")
    gain, dice = {}, np.random.default_rng(0)
    for c, g in G.items():
        k = sorted(set(g) & set(base))
        s, b = np.array([g[i]["score"] for i in k], float), np.array([base[i]["score"] for i in k], float)
        draw = dice.integers(len(k), size=(20000, len(k)))
        ci = lambda x: "[{:.1f}, {:.1f}]".format(*np.percentile(x[draw].mean(1), [2.5, 97.5]))
        gain[c] = dict(zip(k, s - b))
        mean = lambda n: 100 * np.mean([g[i][n] for i in k])
        print(f"{c:12s} {s.mean():5.1f} {ci(s):14s} gain {(s - b).mean():+5.1f} {ci(s - b):14s} {len(k)} mazes; better in {(s > b).sum()}, worse in {(s < b).sum()}; nothing in the second half in "
              f"{sum(g[i]['late'] == 0 for i in k)} (first line: {sum(base[i]['late'] == 0 for i in k)}); left and right on the spot {mean('stuck'):.0f}% of its steps, spinning on {mean('spins'):.0f}%; "
              f"its own choice is the teacher's in {mean('like'):.0f}%; another command than its own is given in {mean('given'):.0f}%")

    def share(a, b):
        k = sorted(set(gain[a]) & set(gain[b]))
        x, y = (np.array([gain[c][i] for i in k]) for c in (a, b))
        draw = dice.integers(len(k), size=(20000, len(k)))
        r = x[draw].mean(1) / np.where(np.abs(y[draw].mean(1)) < 1e-9, np.nan, y[draw].mean(1))
        d = np.percentile((y - x)[draw].mean(1), [2.5, 97.5])
        print(f"gain of `{a}` over gain of `{b}`: {x.mean() / y.mean():.2f} [{np.nanpercentile(r, 2.5):.2f}, {np.nanpercentile(r, 97.5):.2f}]; `{b}` - `{a}` = {(y - x).mean():+.1f} [{d[0]:.1f}, {d[1]:.1f}]")

    for a, b in (("holds", "hidden"), ("holds 2 m", "hidden"), ("detours", "hidden"), ("no detours", "hidden"), ("no detours", "detours")):
        if a in gain and b in gain:
            share(a, b)


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
