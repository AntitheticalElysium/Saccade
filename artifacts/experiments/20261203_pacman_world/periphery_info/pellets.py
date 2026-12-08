"""How visible is a Pac-Man pellet / score digit to the 3x3 periphery input (pool to 3x3 per 32 px cell, round)?"""
import json, numpy as np, torch, torch.nn.functional as F
from saccade import data as D
eps = json.load(open('artifacts/pacman_v1/episodes.json'))
ep = D.Episode(0, 0, eps[0]['frames'] - 1, 'x', 'artifacts/pacman_v1')
fr = D.frames_of(ep, 0, 400)                       # [n, 288, 288, 3]
f = fr[300]
cols, cnt = np.unique(f.reshape(-1, 3), axis=0, return_counts=True)
print('frame', f.shape, 'top colours', [(tuple(c), n) for c, n in sorted(zip(cols.tolist(), cnt), key=lambda x: -x[1])[:8]])
def periph(x):
    c = torch.from_numpy(x).float().reshape(9, 32, 9, 32, 3).permute(0, 2, 4, 1, 3).reshape(81, 3, 32, 32)
    return torch.round(F.adaptive_avg_pool2d(c, 3)).reshape(81, 27)
P0 = periph(f)
# pellets: small blobs of the pellet colour; find the colour whose connected blobs are 2x2
from scipy import ndimage
res = {}
for c in cols[np.argsort(-cnt)][:12]:
    if c.sum() == 0: continue
    m = (f == c).all(-1)
    lab, k = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, k + 1))
    res[tuple(c.tolist())] = (k, np.bincount(sizes.astype(int))[:10].tolist())
print('colour -> (blobs, blob-size histogram)'); [print('  ', k, v) for k, v in res.items()]

# 1. erase each pellet (its 3x3 anti-aliased footprint around the bright centre) and measure the periphery change
centres = np.argwhere((f == [255, 184, 174]).all(-1))
steps = []
for (y, x) in centres:
    g = f.copy()
    win = g[y - 1:y + 2, x - 1:x + 2]
    pel = np.isin(win.reshape(-1, 3).view([('', win.dtype)] * 3), np.array([[255, 184, 174], [128, 92, 87], [64, 46, 44]], np.uint8).view([('', np.uint8)] * 3)).reshape(3, 3)
    win[pel] = 0
    d = (periph(g) - P0).abs()
    steps.append(d.max().item())
steps = np.array(steps)
print(f'pellets {len(steps)}: max periphery-input change per erased pellet (levels of 255): min {steps.min():.0f} median {np.median(steps):.0f} max {steps.max():.0f}; invisible (0): {(steps == 0).sum()}')

# 2. the score: HUD rows (top of the screen) - do different scores give different periphery views, and are they ambiguous?
meta = D.episode_fields(ep)
print('fields', [k for k in meta.keys()])

# 3. which pellet: pellet centres per pooling region (adaptive pool 32 -> 3: regions [0,11), [10,22), [21,32))
bounds = [(0, 11), (10, 22), (21, 32)]
reg = {}
single = (np.array([ndimage.sum((f == [255, 184, 174]).all(-1), ndimage.label((f == [255, 184, 174]).all(-1))[0], [i]) for i in range(1, 1)]))
for (y, x) in centres:
    cy, cx, oy, ox = y // 32, x // 32, y % 32, x % 32
    for ry, (a, b) in enumerate(bounds):
        for rx, (c, d) in enumerate(bounds):
            if a <= oy < b and c <= ox < d:
                reg.setdefault((cy, cx, ry, rx), []).append((y, x))
per = np.array([len(v) for v in reg.values()])
print('pellet pixels per (cell, pooling region):', np.bincount(per).tolist(), '(index = pixels in the region)')

# 4. the score: does the top HUD row's periphery view determine the score?
r = np.asarray(meta['rewards'], dtype=float)
T = len(r)
allf = D.frames_of(ep, 0, T)
score = np.r_[0, np.cumsum(r)][:len(allf)]
views = {}
for t in range(len(allf)):
    v = periph(allf[t])[0:9].numpy().astype(np.int16).tobytes()       # cell row 0: the score line
    views.setdefault(v, set()).add(int(score[t]))
amb = [s for s in views.values() if len(s) > 1]
print(f'frames {len(allf)}, distinct scores {len(set(score.astype(int)))}, distinct top-row views {len(views)}, views shared by >1 score: {len(amb)}', 'examples', [sorted(s)[:6] for s in amb[:4]])
