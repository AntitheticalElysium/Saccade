"""Do sight and depth say where one is? (RESULTS.md, 4.) Nothing is trained: the codes are the maze agent's own (bowl.py's lives), the comparison is written by hand.

    CUDA_VISIBLE_DEVICES= python find.py LIVES_FOLDER OUT.npz MAZE [MAZE ...]
    CUDA_VISIBLE_DEVICES= python find.py table OUT.npz [OUT.npz ...]

Each surface the agent sees now asks those it saw 65 steps ago or more (8,192 of them, drawn at random): where have I seen this? An answer is a point in the world: where that surface was filed. The place from which all that is seen now would lie on the answers is computed in closed form (weighted, in the
plane), and the question is asked again from there, each time for nearer points: ten rounds. Two situations:
    slipped   it believes itself off by 0.5 to 4 m and 10 degrees, in a random direction
    lost      it has no idea: it starts from the four old standpoints whose view looked most alike, each of another spot, and keeps the answer that fits best
Controls: by depth alone (looks count for nothing); by looks that are not its own (another surface's of the same frame).
"""
import sys
from pathlib import Path

import numpy as np

OFF, OLD, ROUNDS, FAR, DRAWN = (.5, 1., 2., 4.), 64, 10, 25., 8192       # DRAWN: how many old surfaces are asked, drawn at random (as many as the motor asks)
LOOK, CUES = 8., ("look and depth", "depth alone", "wrong looks")         # how much a likeness (a cosine) counts, against squared distances in units of the reach


def turn(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def fit(pose, now, code, old, codes, reach, weight):
    """One round of asking from `pose`: now [n, 3] what is seen, from the camera; old [m, 3] where the old surfaces are filed. -> the pose that lays the one on the other; how much of what is seen found an answer, and how near."""
    at = np.concatenate([turn(now[:, :2], pose[2]) + pose[:2], now[:, 2:]], 1)
    at = at.astype(np.float32)
    d = ((at ** 2).sum(1)[:, None] + (old ** 2).sum(1) - 2 * at @ old.T).clip(min=0)
    z = -d / (2 * reach ** 2) + weight * (code @ codes.T)
    top = np.maximum(z.max(1, keepdims=True), weight * .5 - 4.5)         # "nothing": no closer than three reaches at half a likeness
    w = np.exp(z - top)
    none = np.exp(weight * .5 - 4.5 - top[:, 0])
    s = w.sum(1)
    y, k = (w @ old) / np.maximum(s, 1e-9)[:, None], s / (s + none)
    if k.sum() < 3:
        return pose, 0., 9.
    a, b = (k @ now[:, :2]) / k.sum(), (k @ y[:, :2]) / k.sum()
    p, q = now[:, :2] - a, y[:, :2] - b
    angle = np.arctan2((k * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])).sum(), (k * (p * q).sum(1)).sum())
    new = np.r_[b - turn(a, angle), angle]
    miss = np.sqrt((k * ((turn(now[:, :2], angle) + new[:2] - y[:, :2]) ** 2).sum(1)).sum() / k.sum())
    return new, k.mean(), miss


def ask(pose, *world, reach, weight):
    for r in np.geomspace(reach, .25, ROUNDS):
        pose, found, miss = fit(pose, *world, r, weight)
    return pose, found, miss


def run(folder, out, *mazes):
    rows = []
    for n in map(int, mazes):
        z = np.load(Path(folder) / f"maze-{n:02d}.npz")
        g, look = z["geometry"].astype(np.float64), z["look"].astype(np.float64)
        v, x, eye = g[:, :12].reshape(-1, 3, 4), g[:, 12:336].reshape(-1, 81, 4), g[:, 336:339]
        true = np.concatenate([eye[:, :2], np.arctan2(v[:, 2, 1], v[:, 2, 0])[:, None]], 1)
        solid = x[..., 3] < FAR
        code = (look - look.mean((0, 1))) / (look.std((0, 1)) + 1e-6)
        code /= np.linalg.norm(code, axis=-1, keepdims=True)
        rel = np.concatenate([turn(x[..., :2] - eye[:, None, :2], -true[:, None, 2]), x[..., 2:3]], -1)
        rng = np.random.default_rng([9, n])
        for t in range(300, 1001, 50):
            old = slice(0, t - OLD)
            s = solid[old]
            d = np.linalg.norm(true[old, :2] - true[t, :2], axis=1)
            seen = np.mean([(np.square(x[old][s][:, :3] - q).sum(1) < .25).any() for q in x[t][solid[t], :3]]) if solid[t].any() else 0.
            way, side = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])
            mix, few = rng.permutation(solid[t].sum()), rng.permutation(s.sum())[:DRAWN]
            for c in range(len(CUES)):
                now, mine = rel[t][solid[t]], code[t][solid[t]]
                world = now, (mine[mix] if c == 2 else mine).astype(np.float32), x[old][s][few, :3].astype(np.float32), code[old][s][few].astype(np.float32)
                weight = 0. if c == 1 else LOOK
                for o in OFF:
                    start = true[t] + np.r_[o * np.cos(way), o * np.sin(way), side * np.radians(10)]
                    p, found, miss = ask(start, *world, reach=max(o, .5), weight=weight)
                    rows.append((n, t, c, o, np.linalg.norm(p[:2] - true[t, :2]), abs((p[2] - true[t, 2] + np.pi) % (2 * np.pi) - np.pi), seen, d.min(), found, miss))
                alike = (code[old] * (code[t] if c != 2 else code[t][rng.permutation(81)])).sum(-1).mean(1) if c != 1 else -np.abs(np.log(x[old][..., 3]) - np.log(x[t][..., 3])).mean(1)
                best, tries = [], np.argsort(-alike)
                for r in tries:                                          # four standpoints, each of another spot
                    if all(np.linalg.norm(true[r, :2] - true[q, :2]) > 2 or abs((true[r, 2] - true[q, 2] + np.pi) % (2 * np.pi) - np.pi) > .8 for q in best):
                        best.append(r)
                    if len(best) == 4:
                        break
                got = [ask(true[r], *world, reach=1., weight=weight) for r in best]
                p, found, miss = max(got, key=lambda q: q[1] - q[2])
                any_ = min(np.linalg.norm(q[0][:2] - true[t, :2]) for q in got)
                rows.append((n, t, c, 99., np.linalg.norm(p[:2] - true[t, :2]), abs((p[2] - true[t, 2] + np.pi) % (2 * np.pi) - np.pi), seen, d.min(), found, any_))
        print("maze", n, "done", flush=True)
    np.savez_compressed(out, rows=np.array(rows))


def table(*paths):
    r = np.concatenate([np.load(p)["rows"] for p in paths])
    r = r[r[:, 6] >= .5]                                                 # it had seen half of this before
    ids = np.unique(r[:, 0])
    i = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
    def share(q, ok):
        a, b = (np.array([v[q[:, 0] == k].sum() for k in ids]) for v in (ok.astype(float), np.ones(len(q))))
        lo, hi = np.percentile(a[i].sum(1) / b[i].sum(1), [2.5, 97.5])
        return f"{100 * a.sum() / b.sum():3.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"
    print(f"{len(ids)} mazes, {len(np.unique(r[:, :2], axis=0))} frames of which half had been seen 65 steps ago or more. How often it ends within 25 cm and 5 degrees of the truth, in % (in brackets, the 95% interval); then within 1 m; then its median error in cm")
    for o in (*OFF, 99.):
        print(f"\n{'lost: no idea where it is' if o == 99 else f'slipped by {o} m and 10 degrees'}")
        for c, name in enumerate(CUES):
            q = r[(r[:, 2] == c) & (r[:, 3] == o)]
            line = f"  {name:16s}{share(q, (q[:, 4] < .25) & (q[:, 5] < np.radians(5))):>18s}{share(q, q[:, 4] < 1):>18s}{100 * np.median(q[:, 4]):8.0f}"
            print(line + (f"      one of its four guesses is within 1 m: {share(q, q[:, 9] < 1)}" if o == 99 else ""))


if __name__ == "__main__":
    table(*sys.argv[2:]) if sys.argv[1] == "table" else run(*sys.argv[1:])
