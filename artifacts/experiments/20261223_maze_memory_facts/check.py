"""The extraction against slow, separate references: the encoder's pooling, the arm's address (space.py), and the judge's rays."""
import sys
from pathlib import Path

import numpy as np
import torch

import extract as X

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261222_maze_3d/saccade"))
import space as SP

raw = np.load(X.RAW / "raw-00002.npz")
rng = np.random.default_rng(0)
img = torch.from_numpy(raw["3_image"][500, ..., :3])
mine = np.einsum("rhcwk,ih,jw->rcijk", img.numpy().reshape(9, 7, 9, 7, 3).astype(np.float32), X.POOL, X.POOL).reshape(81, 27)
cells = img.reshape(9, 7, 9, 7, 3).permute(0, 2, 4, 1, 3).reshape(-1, 3, 7, 7).float()
print("pooling equals the encoder's:", np.abs(torch.nn.functional.adaptive_avg_pool2d(cells, 3).permute(0, 2, 3, 1).reshape(81, 27).numpy() - mine).max() < 1e-4)
cam, rot, dep = raw["3_cam"], raw["3_rot"].reshape(-1, 3, 3), raw["3_depth"].reshape(-1, 81).astype(float)
g = torch.from_numpy(SP.camera(cam, rot, dep, X.FOCAL, X.MID, 7)).double()
uv, w = SP.project(SP.view(g[700]), SP.point(g[:696])[..., :3])
x = cam[:, None] + np.einsum("tij,cj,tc->tci", rot, X.RAY[4::9], dep)
c, r, d = X.project(x[:696].reshape(-1, 3), cam[700:701], rot[700:701])
mine, theirs = np.stack([c[0], r[0]], 1) / 7, uv.numpy().reshape(-1, 2)
on = (w.numpy().ravel() > 0.05) & ((theirs >= 0) & (theirs < 9)).all(1) & (dep[:696].ravel() < 99)
off = np.abs(mine - theirs)[on].max(1)
print(f"addresses against the arm's, {on.sum()} points in view: median difference {np.median(off):.1e} cells, largest {off.max():.1e}, another cell {(np.floor(mine) != np.floor(theirs))[on].any(1).sum()}")
p = np.load(X.RAW.parent / "panel/dev.npz")
order, same = [tuple(v) for v in p["mazes"]], np.zeros((5, 5), int)
for n in range(0, 96, 8):
    G, j = order[n]
    raw = np.load(X.RAW / f"raw-{G:05d}.npz")
    q = lambda k: raw[f"{j}_{k}"]
    m = p["cell_maze"] == n
    for t in np.unique(p["cell_t"][m]):
        i = m & (p["cell_t"] == t)
        np.add.at(same, (p["cell_label"][i], X.labels(q("cam"), q("rot").reshape(-1, 3, 3), q("image")[..., 3], int(t))[0]), 1)
print("the judge's labels (rows: none, new, just, middle, return) against these:\n", same, "\nlong returns by both, of the judge's:", (same[4, 4] / same[4].sum()).round(3), "of these:", (same[4, 4] / same[:, 4].sum()).round(3))
