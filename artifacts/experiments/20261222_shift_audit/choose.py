"""Which of a place's sightings should be recalled? The same cells and scores as appearance.py (mazes, cells and sources clear of the
coloured border), with different choices among all the sightings that land in the cell. Colour explained by copying the choice, and
by the choice seen through the new viewpoint. Data only.
    PYTHONPATH=<the maze arm> python -P choose.py"""
import numpy as np, torch, torch.nn.functional as F
from saccade import data as D, space as SP, train as TR
from appearance import coarse, r2
torch.set_num_threads(3)
dev = D.load_split(TR.load_cfg())["dev"]
ring = torch.tensor([(i // 9 in (0, 8)) or (i % 9 in (0, 8)) for i in range(81)])
NAMES = ["newest that lands there (any depth)", "newest at the right depth", "right depth, most similar viewing direction", "right depth, most similar direction and distance", "right depth, seen from nearest", "no depth given: most similar direction and distance", "best possible choice (oracle, by colour)"]
rows, strict, count = [], [], []
for m, e in enumerate(dev):
    E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); f = torch.from_numpy(E["observations"].numpy()); rng = np.random.default_rng(m); eye = -torch.linalg.solve(SP.view(g)[:, :, :3].double(), SP.view(g)[:, :, 3:].double())[..., 0]
    for t in np.sort(rng.integers(64, len(g), 12)):
        t = int(t); x = SP.point(g[:t - 4]); V = SP.view(g[t]); P = SP.point(g[t]); true = P[:, 3]; uv, w = SP.project(V, x[..., :3]); c = uv.floor()
        on = (w > .05) & ((c >= 0) & (c < 9)).all(-1) & ~ring[None] & (x[..., 3] < 99); r, s = on.nonzero(as_tuple=True); cell = (c[r, s, 1] * 9 + c[r, s, 0]).long(); d = w[r, s]
        k = ~ring[cell] & (true[cell] < 99); r, s, cell, d = r[k], s[k], cell[k], d[k]
        if not len(r): continue
        X = x[r, s, :3].double(); a = F.normalize(X - eye[t], dim=-1); b = F.normalize(X - eye[r], dim=-1); ang = torch.arccos((a * b).sum(-1).clamp(-1, 1)); sc = (x[r, s, 3] / d).log().abs().double()
        ok = (d / true[cell]).log().abs() < .15
        C = coarse(f[:t - 4])[r, s]; now = coarse(f[t:t + 1])[0]; miss = (C[..., :3] - now[cell][..., :3]).square().mean((1, 2)).double()
        recent = r.double() * 100 + s
        def pick(score, keep):
            best = torch.full((81,), -1e18, dtype=torch.float64).scatter_reduce(0, cell[keep], score[keep], "amax"); i = torch.full((81,), -1); h = (keep & (score == best[cell])).nonzero()[:, 0]; i[cell[h]] = h; return i
        every = torch.ones_like(ok); choices = [pick(recent, every), pick(recent, ok), pick(-ang, ok), pick(-(ang / .5 + sc / .4), ok), pick(-x[r, s, 3].double(), ok), pick(-(ang / .5 + sc / .4), every), pick(-miss, every)]
        use = (choices[1] >= 0).nonzero()[:, 0]                          # cells with at least one sighting at the right depth
        if not len(use): continue
        n = torch.bincount(cell[ok], minlength=81)[use]; same = (X[choices[1][use]] - P[use, :3].double()).norm(dim=-1) / (true[use] * .184)   # distance in cells of the target
        rows.append((now[use], torch.stack([C[q[use]] for q in choices], 1), use, torch.stack([ang[q[use]] for q in choices], 1))); strict.append(same); count.append(n)
now, C, cell, ang = (torch.cat([q[i] for q in rows]) for i in range(4)); same, count = torch.cat(strict), torch.cat(count)
base = torch.stack([now[cell == c].mean(0) if (cell == c).any() else now.mean(0) for c in range(81)])[cell]
print(f"{len(now)} cells with a sighting at the right depth; {float(count.float().median()):.0f} such sightings in the median cell")
for i, n in enumerate(NAMES): print(f"  {n:54s} copied {r2(C[:, i][..., :3], now[..., :3], base[..., :3]):6.1f}%   median angle to the asking view {float(torch.rad2deg(ang[:, i]).median()):4.0f} degrees")
