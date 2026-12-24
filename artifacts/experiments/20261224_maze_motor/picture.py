"""Can the agent ask its memory for a thing by picturing it? No reader is trained here.

The colour asked for, as a plain picture at four distances, goes through Saccade's own perception; the mean code of its cells is the question. It is
compared (cosine, each channel centred and scaled over the store) with every percept code stored since the maze began, up to the denoiser's window.
The object test's questions (20261223_maze_object_test): things seen before and out of view for 65 steps, and things never seen. Then: where was
the best match (its cell's own depth and pose), and how far is that from the object?

    CUDA_VISIBLE_DEVICES= PYTHONPATH=../20261222_maze_3d python -P picture.py            # -> picture.txt
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("20261222_maze_3d", "20261223_maze_object_test", "20261223_maze_memory_facts")]
import probe as B
from extract import RAW
from saccade import model as M

torch.set_num_threads(3)
ck = torch.load(HERE.parents[2] / "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
world = M.M0(ck["cfg"])
world.load_state_dict(ck["model"])
eye = world.perception.eval()
pool = torch.cat([z["code"][::7].flatten(0, 1).float() for _, _, z in B.load(range(132, 134), "maze10/percept")])
mean, std = pool.mean(0), pool.std(0).clamp(min=1e-4)
white = lambda x: F.normalize((x - mean) / std, dim=-1)
FOCAL, MID = 32 / np.tan(np.radians(40)), 32.
at = 7 * np.arange(9) + 3
RAY = np.stack([(np.tile(at, 9) + .5 - MID) / FOCAL, -(np.repeat(at, 9) + .5 - MID) / FOCAL, -np.ones(81)], 1)


@torch.no_grad()
def picture(colours):
    depths = torch.tensor([90, 110, 130, 150], dtype=torch.uint8)
    f = torch.zeros(len(colours), 4, 63, 63, 4, dtype=torch.uint8)
    f[..., :3] = (colours * 255).round().clamp(0, 255).to(torch.uint8)[:, None, None, None]
    f[..., 3] = depths[None, :, None, None]
    return white(eye.periphery(f)[0].float().mean((1, 2)))


W = torch.randn(3, len(mean), generator=torch.Generator().manual_seed(0))
ask = {"picturing it": picture, "a random code of its colour": lambda c: F.normalize(c @ W, dim=-1), "picturing another object": lambda c: picture(c.roll(1, 0))}
rows, place, raws = {k: [] for k in ask}, [], {}
for g, j, z in B.load(B.TEST, "maze10/percept"):
    raw = raws.setdefault(g, np.load(RAW / f"raw-{g:05d}.npz"))
    cam, rot = raw[f"{j}_cam"], raw[f"{j}_rot"].reshape(-1, 3, 3)
    was = (cam[:, None] + np.einsum("tij,pj->tpi", rot, RAY) * raw[f"{j}_depth"].reshape(-1, 81, 1))[..., :2]
    q = {k: f(z["colours"].float()) for k, f in ask.items()}
    for t, o, seen in B.questions(z, np.random.default_rng([g, j, 9])):
        code, on = B.store(z, t)
        code = white(code).T
        for k in ask:
            s = q[k][o] @ code
            best = s.argmax(1)
            rows[k] += [(seen[i], int(on[best[i]]) == v + 1, float(s[i, best[i]]), g * 100 + j) for i, v in enumerate(o)]
            if k == "picturing it":
                for i, v in enumerate(o):
                    if seen[i]:
                        true, guess = raw[f"{j}_objects"][v, :2], was[:t - 4].reshape(-1, 2)[int(best[i])]
                        turn = lambda x: np.arctan2(x[1], x[0])
                        gap = np.degrees(turn(guess - cam[t, :2]) - turn(true - cam[t, :2]))
                        place.append((np.linalg.norm(true - cam[t, :2]), np.linalg.norm(guess - true), abs((gap + 180) % 360 - 180)))
for k, r in rows.items():
    r = np.array(r, float)
    a, b = r[r[:, 0] == 1], r[r[:, 0] == 0]
    ids, inv = np.unique(a[:, 3], return_inverse=True)
    s, c = np.bincount(inv, a[:, 1]), np.bincount(inv)
    i = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
    lo, hi = np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5])
    half = np.isin(r[:, 3], ids[::2])                                    # the threshold for "never seen", set on half of the mazes and read on the others
    grid = np.quantile(r[half, 2], np.linspace(0, 1, 201))
    seen, never = half & (r[:, 0] == 1), half & (r[:, 0] == 0)
    cut = max(grid, key=lambda v: (r[seen, 1] * (r[seen, 2] > v)).mean() + (r[never, 2] <= v).mean())
    seen, never = ~half & (r[:, 0] == 1), ~half & (r[:, 0] == 0)
    print(f"{k:30s} points at it {100 * a[:, 1].mean():5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] of {len(a)}; allowed to say 'never seen': finds {100 * (r[seen, 1] * (r[seen, 2] > cut)).mean():.1f}%, "
          f"says so rightly {100 * (r[never, 2] <= cut).mean():.1f}% of {int(never.sum())}")
p = np.array(place)
print(f"where the best match was: the object is {np.median(p[:, 0]):.1f} m away (median); place wrong by {np.median(p[:, 1]):.2f} m (median), within 1 m in {100 * (p[:, 1] < 1).mean():.0f}%; "
      f"direction wrong by {np.median(p[:, 2]):.0f} degrees (median), within 20 in {100 * (p[:, 2] < 20).mean():.0f}%")
