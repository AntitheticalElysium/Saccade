"""What could a perfect recogniser reach on the exam of PLAN.md, if memories are never moved? The same 20 mazes, the same drift as place.py's walks (poor robot), and the ideal head of ../20261227_spatial_belief/drift.py: on half of the steps it recognises an old
standpoint within 1 m and 15 degrees if there is one, never a wrong one, and then knows the way from it to 10 cm and 1.5 degrees.

    CUDA_VISIBLE_DEVICES= python ceiling.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "20261227_spatial_belief"))
import drift, often

WAYS = "never corrected", "only the present corrected", "... and the last stretch bent along", "every position fitted again, at the end"


def one(n):
    true, rel, solid, _ = often.life(n)
    prior, robot = often.before(true, rel, solid, .25), drift.ROBOTS["poor"]
    steps = drift.sensed(true, robot, np.random.default_rng([7, n]))
    seen = drift.recognised(true, 0., np.random.default_rng([8, n]), "maze")
    from_start = lambda at: np.concatenate([drift.turn(at[:, :2], true[0, 2]) + true[0, :2], at[:, 2:] + true[0, 2]], -1)
    paths = [drift.filed(steps, seen, robot, c)[0] for c in (0, 1, 2)]
    paths.append(drift.fitted(paths[1], steps, seen, robot))
    t, c = np.nonzero((prior[0] >= 0) & (np.arange(1001)[:, None] >= 200) & (np.arange(1001)[:, None] % 10 == 0))
    out = []
    for at in map(from_start, paths):
        x = often.lay(rel, at)
        d = np.linalg.norm(x[t, c] - x[prior[0, t, c], prior[1, t, c]], axis=1)
        out.append((100 * (d < .25).mean(), 100 * (d < .5).mean(), np.linalg.norm(at[200:, :2] - true[200:, :2], axis=1).mean()))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        got = np.array(list(pool.map(one, range(5, 25))))                # [mazes, ways, 3]
    draw = np.random.default_rng(0).integers(20, size=(4000, 20))
    for w, name in enumerate(WAYS):
        lo, hi = np.percentile(got[draw, w].mean(1), [2.5, 97.5], axis=0)
        print(f"{name:42s}" + "   ".join(f"{k} {m:.2f} [{a:.2f}, {b:.2f}]" for k, m, a, b in zip(("within 25 cm %", "within 50 cm %", "off, m"), got[:, w].mean(0), lo, hi)))
