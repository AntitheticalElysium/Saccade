"""Is the teacher's collection whole, and what is in it?    python census.py      # -> census.txt; stops at the first maze that isn't right"""
from pathlib import Path

import numpy as np

R = Path.home() / ".cache/saccade_runs"
GROUPS = {"train": range(10, 130), "monitor": range(0, 2), "held out for checks": range(2, 6), "probes": range(132, 142)}
total = 0
for split, groups in GROUPS.items():
    size = {9: [], 15: []}
    for g in groups:
        z, raw = np.load(R / f"20261224_maze_teacher/labels/label-20261223_maze_judge-{g:05d}.npz"), np.load(R / f"20261223_maze_judge/raw/raw-{g:05d}.npz")
        assert len(z.files) == 72, g
        for j in range(24):
            teach, taught, noticed = (z[f"{j}_{k}"] for k in ("teach", "taught", "noticed"))
            n, goal, pixels = len(raw[f"{j}_colours"]), raw[f"{j}_goal"][:1000], raw[f"{j}_shown_pixels"][:1000]
            assert teach.shape == taught.shape == noticed.shape == (1000, n) and teach.max() < 6 and n == {9: 3, 15: 6}[int(raw[f"{j}_size"])], (g, j)
            assert np.array_equal(noticed, np.maximum.accumulate(pixels >= 25, 0)), (g, j)          # noticed: from the step it first fills 25 pixels, and never undone
            hidden = noticed.astype(bool) & (pixels < 25)
            own = np.take_along_axis(teach, goal[:, None].astype(int), 1)[:, 0]
            size[int(raw[f"{j}_size"])].append((taught.mean(), noticed.mean(), (hidden * taught).mean(), (own == raw[f"{j}_action"]).mean(),
                                                np.mean([len(np.unique(r)) > 1 for r in teach]), *np.bincount(teach.ravel(), minlength=6)[1:] / teach.size))
    for s, rows in size.items():
        m, total = np.mean(rows, 0), total + len(rows) * 1000 * {9: 3, 15: 6}[s]
        print(f"{split:20s} {s:2d} x {s:<2d} {len(rows):5d} mazes | a lesson {100 * m[0]:.1f}% | the thing noticed before {100 * m[1]:.0f}%, and not in view now {100 * m[2]:.0f}% | the recorded player did the same {100 * m[3]:.0f}% | "
              f"the command depends on the goal in {100 * m[4]:.0f}% of the moments | forward, left, right, forward-left, forward-right {(100 * m[5:]).round().astype(int).tolist()}%")
print(f"{total / 1e6:.1f} million lessons, {sum(p.stat().st_size for p in (R / '20261224_maze_teacher/labels').glob('*.npz')) / 2 ** 20:.0f} MB")
