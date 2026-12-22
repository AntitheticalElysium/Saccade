"""Which stored point should the newest-first heads meet first? Geometry only, the recall panel's 2,304 DEV frames: how often the first
point in each order lies on the surface the cell shows (within 15% of its distance), over cells with a candidate. (order.txt)
    PYTHONPATH=<this folder> python -P order.py"""
import numpy as np, torch
from saccade import data as D, space as SP, train as TR
dev = D.load_split(TR.load_cfg())["dev"]
size = [D.episode_fields(e)["size"] for e in dev]
mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s]]
NAMES = ("newest frame, by cell index (now)", "newest frame, nearest first", "newest frame, farthest first", "newest frame, no sky, nearest first", "nearest of all", "any point of the newest frame")
got, n, tie = np.zeros((2, len(NAMES))), np.zeros(2), np.zeros(2)
for m, e in enumerate(mazes):
    g = torch.as_tensor(D.episode_fields(e)["geometry"].numpy())
    rng = np.random.default_rng([m // 2 * 2, m % 2])
    for t in np.sort(rng.choice(np.arange(64, len(g)), 24, replace=False)):
        t = int(t); x = SP.point(g[:t]); uv, w = SP.project(SP.view(g[t]), x[..., :3]); c = uv.floor(); true = SP.point(g[t])[:, 3]
        inside = (w > SP.NEAR) & ((c >= 0) & (c < 9)).all(-1); r, s = inside.nonzero(as_tuple=True); cell = (c[r, s, 1] * 9 + c[r, s, 0]).long(); d = w[r, s]
        ok = (d / true[cell]).log().abs() < .15; last = torch.zeros(81, dtype=torch.long).scatter_reduce(0, cell[ok], r[ok] + 1, "amax"); age = torch.where(last > 0, t - last + 1, 0)
        old = r < t - 4; r, s, cell, d, ok = r[old], s[old], cell[old], d[old], ok[old]; far = x[r, s, 3] > 99
        newest = torch.full((81,), -1).scatter_reduce(0, cell, r, "amax"); fin = torch.full((81,), -1).scatter_reduce(0, cell[~far], r[~far], "amax")
        def first(score, keep):                                          # the point with the highest score in each cell
            best = torch.full((81,), -1e9, dtype=torch.float64).scatter_reduce(0, cell[keep], score[keep], "amax"); out = torch.zeros(81, dtype=torch.bool); hit = keep & (score == best[cell]); out[cell[hit]] = ok[hit]; return out
        N = r == newest[cell]; F = ~far & (r == fin[cell]); a = torch.zeros(81, dtype=torch.bool); a[cell[N & ok]] = True
        R = torch.stack([first(s.double(), N), first(-d.double(), N), first(d.double(), N), first(-d.double(), F), first(-d.double(), torch.ones_like(N)), a]).numpy()
        many = (torch.bincount(cell[N], minlength=81) > 1).numpy(); base = ((true < 99) & (newest >= 0)).numpy()
        for i, k in enumerate((base, base & (age >= 65).numpy())):
            got[i] += R[:, k].sum(1); n[i] += k.sum(); tie[i] += (many & k).sum()
for i, k in enumerate(("every cell showing a surface", "last seen 65 or more steps ago")):
    print(f"{k}: {int(n[i])} cells, {100 * tie[i] / n[i]:.0f}% with several points from the newest frame"); [print(f"   {a:42s}{100 * v / n[i]:5.1f}%") for a, v in zip(NAMES, got[i])]
