"""Every stored patch of the large mazes, as the finished maze world codes it: what (its percept code), where (its point), and the player's path.

    PYTHONPATH=../20261222_maze_3d ../../../.venv/bin/python -P gather.py      # -> OUT/patches.pt
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("20261222_maze_3d",)]
from saccade import model as M

RAW, OUT = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw", Path.home() / ".cache/saccade_runs/20261225_free_questions"
FOCAL, at = 32 / np.tan(np.radians(40)), 7 * np.arange(9) + 3
RAY = np.stack([(np.tile(at, 9) + .5 - 32) / FOCAL, -(np.repeat(at, 9) + .5 - 32) / FOCAL, -np.ones(81)], 1)
GROUPS, SCALE = [*range(10, 90), *range(132, 142)], 127 / 3.             # codes lie in [-3, 3]

ck = torch.load(HERE.parents[2] / "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
world = M.M0(ck["cfg"])
world.load_state_dict(ck["model"])
eye = world.perception.cuda().eval()


@torch.no_grad()
def code(images):
    return torch.cat([eye.periphery(f.cuda())[0].float().mul(SCALE).round().clamp(-127, 127).to(torch.int8).cpu() for f in torch.from_numpy(images).split(512)])


def read(g):
    raw, rows = np.load(RAW / f"raw-{g:05d}.npz"), []
    for j in range(24):
        if int(raw[f"{j}_size"]) == 15:
            q = lambda k: raw[f"{j}_{k}"]
            T, cam, rot, depth = 1001, q("cam"), q("rot").reshape(-1, 3, 3), q("depth").reshape(-1, 81)
            x = cam[:, None] + np.einsum("tij,cj,tc->tci", rot, RAY, depth.astype(float))
            shown = (q("shown") if f"{j}_shown" in raw else np.zeros((T, 63, 63), np.uint8)).reshape(T, 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(T, 81, 49)
            pixels = np.stack([(shown == o).sum(-1) for o in range(1, 7)], -1)
            rows.append((q("image"), dict(name=g * 100 + j, x=torch.from_numpy(np.where(depth[..., None] < 95, x, np.nan).astype(np.float16)),
                         d=torch.from_numpy(depth.astype(np.float16)), cam=torch.from_numpy(cam[:, :2].astype(np.float32)),
                         ahead=torch.from_numpy(-rot[:, :2, 2].astype(np.float32)), action=torch.from_numpy(q("action")), goal=torch.from_numpy(q("goal")),
                         colours=torch.from_numpy(q("colours")), objects=torch.from_numpy(q("objects")[:, :2].astype(np.float32)),
                         on=torch.from_numpy(np.where(pixels.max(-1) >= 4, pixels.argmax(-1) + 1, 0).astype(np.uint8)))))   # (known for the judge's mazes only)
    return rows


out = []
with ThreadPoolExecutor(2) as pool:
    for i in range(0, len(GROUPS), 2):
        for rows in pool.map(read, GROUPS[i:i + 2]):
            out += [dict(f, p=code(im)) for im, f in rows]
        if i % 20 == 0:
            print(GROUPS[i], len(out), flush=True)
z = {k: torch.stack([torch.as_tensor(o[k]) for o in out]) for k in out[0]}

# the thing asked for, as a plain picture of its colour at four distances (20261224_maze_motor/picture.py)
with torch.no_grad():
    f = torch.zeros(len(out), 6, 4, 63, 63, 4, dtype=torch.uint8)
    f[..., :3] = (z["colours"] * 255).round().clamp(0, 255).to(torch.uint8)[:, :, None, None, None]
    f[..., 3] = torch.tensor([90, 110, 130, 150], dtype=torch.uint8)[:, None, None]
    z["picture"] = torch.cat([eye.periphery(q.cuda())[0].float().mean((2, 3)).cpu() for q in f.split(16)])
torch.save(z, OUT / "patches.pt")
print({k: (tuple(v.shape), v.dtype) for k, v in z.items()})
