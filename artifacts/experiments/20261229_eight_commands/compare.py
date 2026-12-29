"""Two motors on the same 96 recorded walks, moment by moment: where remembered walls decide between left and right, how often each takes the right side, by how long ago the wall was seen.

    ~/.cache/sims/memory-maze-venv/bin/python compare.py A B        # folders of 20261229_motor_diagnosis' cache ("december": December's own); B is judged against A
                                                                    # (each has its points-walks-*.npz: MOTOR=A python ../20261229_motor_diagnosis/in_memory.py dump SIZE)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261229_motor_diagnosis"))
import in_memory as M

SIDE = M.SIDE


def moments(folders, size):
    """-> per moment in which remembering walls changes the side: its walk, how old the wall is (0: last 4 frames, 1, 2, 3), and what each motor does: right (1), wrong (0), no turn (nan)."""
    M.GAMES = folders[0]
    K, out, d = M.over(M.spans, "walks", size)
    plans, walk = np.concatenate(out, 1), np.concatenate([np.full(o.shape[1], k) for k, o in enumerate(out)])
    p, f = plans[:2]
    said = []
    for folder in folders:
        with np.load(folder / f"points-walks-{size}.npz") as g:
            said.append(np.concatenate([g[f"{k}_a"] for k in range(K)]))
            assert np.array_equal(d.y, np.concatenate([g[f"{k}_y"] for k in range(K)])), "other walks, or other requests"
    q = (p >= 0) & (d.y < 6) & (p != f) & (p == d.y) & (SIDE[p] * SIDE[f] < 0)
    age = np.select([plans[2] == p, plans[3] == p, plans[4] == p], [0, 1, 2], 3)
    return walk[q] + 1000 * size, age[q], [np.where(SIDE[a[q]] == 0, np.nan, SIDE[a[q]] == SIDE[p[q]]) for a in said]


def main(a, b):
    folders = [M.OUT / ("" if x == "december" else x) for x in (a, b)]
    parts = {size: moments(folders, size) for size in (9, 15)}
    whole = [np.concatenate([parts[s][i] for s in parts]) for i in (0, 1)] + [[np.concatenate([parts[s][2][m] for s in parts]) for m in (0, 1)]]
    dice = np.random.default_rng(0)
    print(f"Left or right, where a remembered wall decides: the right side. {b} against {a}, paired by walk, 95% intervals")
    for title, (walk, age, right) in (("small mazes", parts[9]), ("large mazes", parts[15]), ("both", whole)):
        for name, on in (("wall seen in the last 4 frames", age == 0), ("5 to 16 frames ago", age == 1), ("17 to 64 frames ago", age == 2), ("longer ago", age == 3), ("ALL OLDER THAN 4 FRAMES", age > 0)):
            ids = np.unique(walk)
            total = np.array([[(np.nansum(r[on & (walk == w)]), np.isfinite(r[on & (walk == w)]).sum()) for r in right] for w in ids], float)      # [walks, motors, (right, turns)]
            draws = total[dice.integers(len(ids), size=(5000, len(ids)))].sum(1)
            gap = draws[:, 1, 0] / draws[:, 1, 1] - draws[:, 0, 0] / draws[:, 0, 1]
            r = total.sum(0)[:, 0] / total.sum(0)[:, 1]
            print(f"   {title:12s} {name:32s} {100 * r[0]:3.0f}% -> {100 * r[1]:3.0f}%   {100 * (r[1] - r[0]):+5.1f} {np.percentile(100 * gap, [2.5, 97.5]).round(1).tolist()}   ({int(on.sum())} moments)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
