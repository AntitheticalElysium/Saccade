"""When was a cell's surface last VISIBLE, whatever the memory stored? Codex's question (20261222_camera_transfer), answered from the
recorded depth images instead of the simulator: today's centre point is projected into every earlier frame; it was visible there if it
fell inside the picture (clear of the border) and that pixel's depth agrees with its distance (within 8%). The recall panel's 2,304 frames.
    PYTHONPATH=<the maze arm>:. python -P visible.py"""
import numpy as np, torch
from saccade import data as D, space as SP, train as TR
torch.set_num_threads(3); dev = D.load_split(TR.load_cfg())["dev"]; size = [D.episode_fields(e)["size"] for e in dev]
mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s]]; A, B = [], []
for m, e in enumerate(mazes):
    E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); depth = .1 * 1000 ** (E["observations"][..., 3].float() / 255); rng = np.random.default_rng([m // 2 * 2, m % 2])
    for t in np.sort(rng.choice(np.arange(64, len(g)), 24, replace=False)):
        t = int(t); P = SP.point(g[t]); true = P[:, 3]; solid = true < 99
        uv, w = SP.project(SP.view(g[:t])[:, None], P[None, :, :3]); px = (uv * 7).floor().long(); on = (w > .1) & ((px >= 2) & (px < 62)).all(-1)
        seen = on & ((depth[torch.arange(t)[:, None], px[..., 1].clamp(0, 62), px[..., 0].clamp(0, 62)] / w.clamp(min=.1)).log().abs() < .08)
        last = torch.where(seen, torch.arange(1, t + 1)[:, None], 0).amax(0); A.append(torch.where(solid, torch.where(last > 0, t - last + 1, 0), -1))
        x = SP.point(g[:t]); u, ww = SP.project(SP.view(g[t]), x[..., :3]); c = u.floor(); cell = (c[..., 1].clamp(0, 8) * 9 + c[..., 0].clamp(0, 8)).long(); ok = (ww > .05) & ((c >= 0) & (c < 9)).all(-1) & ((ww / true[cell]).log().abs() < .15)
        r, s = ok.nonzero(as_tuple=True); l = torch.zeros(81, dtype=torch.long).scatter_reduce(0, cell[r, s], r + 1, "amax"); B.append(torch.where(solid, torch.where(l > 0, t - l + 1, 0), -1))
v, j = torch.cat(A), torch.cat(B); s = v >= 0; n = int(s.sum()); q = s & (j >= 65)
print(f"{n} surface cells. Old judge: 65+ steps {int(q.sum())}, never {int((s & (j == 0)).sum())}")
print(f"  of the 65+: truly visible in the last 8 steps {int((q & (v > 0) & (v <= 8)).sum())}, truly 65+ {int((q & (v >= 65)).sum())}, truly never {int((q & (v == 0)).sum())}")
print(f"By visibility: 65+ {int((s & (v >= 65)).sum())}, never {int((s & (v == 0)).sum())}; visible before but not in the last 8 steps {100 * float((s & (v > 8)).sum()) / n:.1f}%, not in the last 4 {100 * float((s & (v > 4)).sum()) / n:.1f}%")
np.savez_compressed("visible.npz", visible=v.numpy().astype(np.int16), judge=j.numpy().astype(np.int16))
act, mo = [D.episode_fields(e)["actions_taken"].numpy() for e in dev], [D.episode_fields(e)["geometry"].numpy()[1:, -3:] for e in dev]; K = 8
H = np.concatenate([np.stack([np.eye(6)[a[K - i:len(a) - i]] for i in range(K + 1)], 1).reshape(len(a) - K, -1) for a in act]); Y = np.concatenate([q[K:] for q in mo]); half = np.repeat(np.arange(96) % 2 == 0, len(act[0]) - K)
for k in (1, 2, 9): B_ = np.c_[np.ones(len(H)), H[:, :6 * k]]; W, *_ = np.linalg.lstsq(B_[half], Y[half], rcond=None); print(f"motion from the present command and {k - 1} earlier ones, seeing nothing: {100 * (1 - ((Y[~half] - B_[~half] @ W) ** 2).sum(0) / ((Y[~half] - Y[~half].mean(0)) ** 2).sum(0)).round(4)}% (forward, left, turn)")
