"""What could a learned reader recall from what it is told about each sighting? A small scorer (softmax over a cell's sightings, the
answer the weighted mean of their coarse patches) trained on half the DEV mazes and read on the other half, with different facts per
sighting. No model of ours: it bounds what the arm's pair terms can carry. Cells and sources clear of the coloured border.
    PYTHONPATH=<the maze arm>:. python -P reader.py"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from saccade import data as D, space as SP, train as TR
from appearance import coarse, r2
torch.set_num_threads(4); torch.manual_seed(0)
dev = D.load_split(TR.load_cfg())["dev"]; MAXC = 96
ring = torch.tensor([(i // 9 in (0, 8)) or (i % 9 in (0, 8)) for i in range(81)]); out = {k: [] for k in ("f", "v", "ok", "y", "cell", "maze", "right")}
for m, e in enumerate(dev):
    E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); f = torch.from_numpy(E["observations"].numpy()); rng = np.random.default_rng(m); eye = -torch.linalg.solve(SP.view(g)[:, :, :3].double(), SP.view(g)[:, :, 3:].double())[..., 0]; cf = coarse(f)[..., :3] / 255
    for t in np.sort(rng.integers(64, len(g), 12)):
        t = int(t); x = SP.point(g[:t - 4]); V = SP.view(g[t]); true = SP.point(g[t])[:, 3]; uv, w = SP.project(V, x[..., :3]); c = uv.floor()
        on = (w > .05) & ((c >= 0) & (c < 9)).all(-1) & ~ring[None] & (x[..., 3] < 99); r, s = on.nonzero(as_tuple=True); cell = (c[r, s, 1] * 9 + c[r, s, 0]).long(); k = ~ring[cell] & (true[cell] < 99); r, s, cell = r[k], s[k], cell[k]; d = w[r, s]
        if not len(r): continue
        X = x[r, s, :3].double(); a, b = F.normalize(X - eye[t], dim=-1), F.normalize(X - eye[r], dim=-1); cos = (a * b).sum(-1).float(); off = (uv - c - .5)[r, s]
        depth, near, age = d.log(), (x[r, s, 3] / d).log(), (t - r).float().log(); wrong = (d / true[cell]).log().abs()
        feats = torch.stack([age, depth, depth ** 2, near, near ** 2, (off ** 2).sum(-1), near * depth, cos, wrong, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).float()], -1)
        for q in cell.unique():
            i = (cell == q).nonzero()[:, 0]
            if not (wrong[i] < .15).any(): continue
            i = i[-MAXC:]; n = len(i); P = torch.zeros(MAXC, feats.shape[1]); P[:n] = feats[i]; W = torch.zeros(MAXC, 27); W[:n] = cf[r[i], s[i]].flatten(1); K = torch.zeros(MAXC, dtype=torch.bool); K[:n] = True
            for key, val in zip(out, (P, W, K, cf[t, q].flatten(), q, torch.tensor(m), (wrong[i] < .15).any())): out[key].append(val)
f, v, ok, y, cell, maze = (torch.stack(out[k]) for k in ("f", "v", "ok", "y", "cell", "maze")); mean, std = f[ok].mean(0), f[ok].std(0); f = (f - mean) / std
tr = maze % 4 < 2; base = torch.stack([y[tr & (cell == c)].mean(0) if (tr & (cell == c)).any() else y[tr].mean(0) for c in range(81)])[cell]; print(len(y), "cells,", float(ok.float().sum(1).median()), "sightings in the median cell")
class S(nn.Module):
    def __init__(s, cols): super().__init__(); s.cols = cols; s.c = nn.Embedding(81, 16); s.n = nn.Sequential(nn.Linear(len(cols) + 16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)); s.e = nn.Embedding(81, 1); nn.init.zeros_(s.e.weight)
    def forward(s, f, v, ok, cell, base):
        z = s.n(torch.cat([f[..., s.cols], s.c(cell)[:, None].expand(-1, f.shape[1], -1)], -1))[..., 0].masked_fill(~ok, -1e9); p = torch.cat([s.e(cell), z], 1).softmax(1); return p[:, :1] * base + (p[:, 1:, None] * v).sum(1)
SETS = {"age alone": [0], "the arm's terms (age, distances, offset)": [0, 1, 2, 3, 4, 5, 6], "the arm's terms + viewing direction": [0, 1, 2, 3, 4, 5, 6, 7], "  + which side it was seen from": [0, 1, 2, 3, 4, 5, 6, 7, 9], "  + the true distance (never available)": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
for name, cols in SETS.items():
    torch.manual_seed(0); net = S(cols); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); I = tr.nonzero()[:, 0]; best = -1e9
    for ep in range(14):
        for b in I[torch.randperm(len(I))].split(256): l = (net(f[b], v[b], ok[b], cell[b], base[b]) - y[b]).square().mean(); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): p = torch.cat([net(f[b], v[b], ok[b], cell[b], base[b]) for b in (~tr).nonzero()[:, 0].split(1024)]); best = r2(p, y[~tr], base[~tr])     # the last epoch, never the best
    print(f"  {name:44s} recalls {best:5.1f}% of the colour on unseen mazes", flush=True)
