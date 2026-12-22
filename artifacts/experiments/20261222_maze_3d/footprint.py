"""What footprints would buy and cost, and the sky as a direction: geometry only, the recall panel's DEV frames. (footprint.txt)
A stored cell covers the asking cells whose centre lies within half its projected size (its angular size times then / now distance).
    PYTHONPATH=<this folder> python -P footprint.py"""
import numpy as np, torch
from saccade import data as D, space as SP, train as TR
dev = D.load_split(TR.load_cfg())["dev"]
size = [D.episode_fields(e)["size"] for e in dev]
mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s]]
CAPS = {"a point (now)": 1, "up to 3 cells wide": 3, "up to 5 cells wide": 5, "no limit": 99}
cover, long, pairs = ({k: np.zeros(2) for k in CAPS} for _ in range(3))
cells, longs, sky = np.zeros(2), np.zeros(2), np.zeros((2, 3)); skyn = 0
for m, e in enumerate(mazes[::2]):
    big, m = int(m * 2 >= 48), m * 2
    g = torch.as_tensor(D.episode_fields(e)["geometry"].numpy()); rng = np.random.default_rng([m, 0])
    centre = torch.stack([torch.arange(81) % 9, torch.arange(81) // 9], -1) + .5
    for t in np.sort(rng.choice(np.arange(64, len(g)), 24, replace=False))[::2]:
        t = int(t); x = SP.point(g[:t]); V = SP.view(g[t]); true = SP.point(g[t])[:, 3]; solid = true < 99
        uv, w = SP.project(V, x[..., :3]); c = uv.floor(); inside = (w > .05) & ((c >= 0) & (c < 9)).all(-1); ok = inside & ((w / true[(c[..., 1].clamp(0, 8) * 9 + c[..., 0].clamp(0, 8)).long()]).log().abs() < .15)
        rr, ss = ok.nonzero(as_tuple=True); last = torch.zeros(81, dtype=torch.long).scatter_reduce(0, (c[rr, ss, 1] * 9 + c[rr, ss, 0]).long(), rr + 1, "amax"); age = torch.where(last > 0, t - last + 1, 0); L = solid & (age >= 65)
        O = slice(0, max(t - 4, 0)); u, ww, src = uv[O].reshape(-1, 2), w[O].reshape(-1), x[O][..., 3].reshape(-1)
        near = (ww > .05) & (src < 99) & ((u > -3) & (u < 12)).all(-1); u, ww, src = u[near], ww[near], src[near]
        cells[big] += int(solid.sum()); longs[big] += int(L.sum())
        for k, cap in CAPS.items():
            half = (0.5 * src / ww).clamp(0.5, cap / 2) if cap > 1 else torch.full_like(ww, .5)
            hit = ((u[:, None] - centre[None]).abs() <= half[:, None, None]).all(-1); good = hit & ((ww[:, None] / true[None]).log().abs() < .15)
            any_ = good.any(0); cover[k][big] += int((any_ & solid).sum()); long[k][big] += int((any_ & L).sum()); pairs[k][big] += int(hit.sum())
        # the sky: stored at 100 m, or as a direction (the view without its translation)
        s = x[O][..., 3].reshape(-1) > 99
        if s.any() and (~solid).any():
            cam = -torch.linalg.solve(V[:, :3], V[:, 3]); there = -torch.linalg.solve(SP.view(g[O])[:, :, :3], SP.view(g[O])[:, :, 3:])[..., 0]
            ray = x[O][..., :3] - there[:, None]                        # from where it was seen
            far = SP.project(V, cam + ray.reshape(-1, 3)[s])[0]; now = u0 = uv[O].reshape(-1, 2)[s]; front = w[O].reshape(-1)[s] > .05
            for i, q in enumerate((now, far)):
                cc = q.floor(); on = front & ((cc >= 0) & (cc < 9)).all(-1); idx = (cc[on, 1] * 9 + cc[on, 0]).long(); hit = torch.zeros(81, dtype=torch.bool); hit[idx] = True
                sky[i, 0] += int((hit & ~solid).sum()); sky[i, 1] += int((~solid[idx]).sum()); sky[i, 2] += len(idx)
            skyn += int((~solid).sum())
for k in CAPS: print(f"{k:20s} covers {100 * cover[k].sum() / cells.sum():5.1f}% of cells (9x9 {100 * cover[k][0] / cells[0]:.0f}, 15x15 {100 * cover[k][1] / cells[1]:.0f}) | of long returns {100 * long[k].sum() / longs.sum():5.1f}% | candidates x {pairs[k].sum() / pairs['a point (now)'].sum():.2f}")
for n, q in zip(("sky at 100 m (now)", "sky as a direction"), sky): print(f"{n:20s} reaches {100 * q[0] / skyn:5.1f}% of sky cells | {100 * q[1] / q[2]:.1f}% of its candidates fall on cells that show sky")
