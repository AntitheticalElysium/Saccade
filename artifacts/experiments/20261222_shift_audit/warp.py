"""Once a similar view is chosen, does it still matter to know HOW it differs? Copied as it was, moved by the point's offset inside the
cell, or fully seen from the new viewpoint (each target pixel looked up in the old frame along its own ray). Data only.
    PYTHONPATH=<the maze arm>:. python -P warp.py"""
import numpy as np, torch, torch.nn.functional as F
from saccade import data as D, space as SP, train as TR
from appearance import coarse, r2
torch.set_num_threads(3); dev = D.load_split(TR.load_cfg())["dev"]; ring = torch.tensor([(i // 9 in (0, 8)) or (i % 9 in (0, 8)) for i in range(81)]); rows = []
for m, e in enumerate(dev):
    E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); f = torch.from_numpy(E["observations"].numpy()); rng = np.random.default_rng(m); eye = -torch.linalg.solve(SP.view(g)[:, :, :3].double(), SP.view(g)[:, :, 3:].double())[..., 0]
    for t in np.sort(rng.integers(64, len(g), 12)):
        t = int(t); x = SP.point(g[:t - 4]); V = SP.view(g[t]); true = SP.point(g[t])[:, 3]; uv, w = SP.project(V, x[..., :3]); c = uv.floor()
        on = (w > .05) & ((c >= 0) & (c < 9)).all(-1) & ~ring[None] & (x[..., 3] < 99); r, s = on.nonzero(as_tuple=True); cell = (c[r, s, 1] * 9 + c[r, s, 0]).long(); k = ~ring[cell] & (true[cell] < 99); r, s, cell = r[k], s[k], cell[k]
        if not len(r): continue
        d = w[r, s]; X = x[r, s, :3].double(); ang = torch.arccos((F.normalize(X - eye[t], dim=-1) * F.normalize(X - eye[r], dim=-1)).sum(-1).clamp(-1, 1)); sc = (x[r, s, 3] / d).log().abs().double(); score = -(ang / .5 + sc / .4)
        ok = (d / true[cell]).log().abs() < .15; best = torch.full((81,), -1e18, dtype=torch.float64).scatter_reduce(0, cell[ok], score[ok], "amax"); i = torch.full((81,), -1); h = (ok & (score == best[cell])).nonzero()[:, 0]; i[cell[h]] = h; q = (i >= 0).nonzero()[:, 0]
        if not len(q): continue
        R, S_ = r[i[q]], s[i[q]]; fr = f[R]; now = coarse(f[t:t + 1])[0, q]; old = coarse(fr)[torch.arange(len(q)), S_]
        px = torch.arange(63) + .5; yy, xx = torch.meshgrid(px, px, indexing="ij"); K = torch.linalg.inv(V[:, :3].double()); depth = .1 * 1000 ** (f[t, ..., 3].double() / 255)
        def look(depth):
            P = (eye[t] + (torch.stack([xx / 7, yy / 7, torch.ones_like(xx)], -1).double() * depth[..., None]) @ K.T).reshape(9, 7, 9, 7, 3).permute(0, 2, 1, 3, 4).reshape(81, 49, 3)[q]; u, ww = SP.project(SP.view(g[R]).double()[:, None], P); ij = (u * 7).floor().long().clamp(0, 62)
            return torch.round(F.adaptive_avg_pool2d(fr[torch.arange(len(q))[:, None], ij[..., 1], ij[..., 0]].float().reshape(-1, 7, 7, 4).permute(0, 3, 1, 2), 3)).flatten(2).transpose(1, 2)
        at = d[i[q]].double(); flat = torch.zeros(81, dtype=torch.float64); flat[q] = at; plane = flat.reshape(9, 9).repeat_interleave(7, 0).repeat_interleave(7, 1).clamp(min=.1)
        rows.append((now, old, look(plane), look(depth), q))
now, old, one, full, q = (torch.cat([z[i] for z in rows]) for i in range(5)); base = torch.stack([now[q == c].mean(0) if (q == c).any() else now.mean(0) for c in range(81)])[q]
for n, v in (("copied as it was", old), ("moved and scaled by the stored point's own distance", one), ("seen from the new viewpoint, true shape", full)): print(f"  {n:54s}{r2(v[..., :3], now[..., :3], base[..., :3]):6.1f}% of the colour   ({len(now)} cells)")
