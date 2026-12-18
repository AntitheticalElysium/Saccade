"""Extract frozen AP1 measurements from real rendered inputs. Physical positions index the experiment only."""

import numpy as np
import torch
import time
import sys
from pathlib import Path
from saccade import model as M

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
CK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
COLS = np.arange(63).reshape(7, 9)
L, R, MID = [COLS[:, i : i + 3].ravel() for i in (0, 6, 3)]


def arrays(row, which):
    j, a, b, u, q, c, r, life_b, life_q, x, y = row.T
    direct = np.where(r[:, None] > 0, L, R.reshape(7, 3)[:, ::-1].flatten())
    far = np.where(r[:, None] > 0, R, L.reshape(7, 3)[:, ::-1].flatten())
    center = np.where(r[:, None] > 0, MID, MID.reshape(7, 3)[:, ::-1].flatten())
    idx = np.searchsorted(
        which[:, 0] * 128 + which[:, 1], np.stack([a, a, b, b, u, u, q, c], 1) * 128 + j[:, None]
    )
    assert (which[idx, 1] == j[:, None]).all()
    assert np.array_equal(which[idx, 0], np.stack([a, a, b, b, u, u, q, c], 1))
    slots = np.stack([direct, far, direct, far, direct, far, center, far], 1)
    return idx, slots


@torch.no_grad()
def run(i, v):
    while not (RUN / f"obs{i}.npz").exists():
        if "--wait" not in sys.argv:
            return
        time.sleep(5)
    raw = np.load(RUN / f"obs{i}.npz")
    data = np.load(RUN / f"world{i}.npz")
    rows = raw["rows"]
    timeids = raw["which"]
    idx, slots = arrays(rows, timeids)
    rgb = raw["frames"]
    print("load", i, rgb.shape, len(rows), flush=True)
    p = []
    vlight = []
    for f in torch.from_numpy(rgb).split(256):
        h, illum = v.periphery(f)
        p.append(h.half())
        vlight.append(illum.half())
    per = torch.cat(p).numpy()
    lamp = torch.cat(vlight).numpy()
    assert np.isfinite(per).all() and np.isfinite(lamp).all()
    feat = per[idx[:, :, None], slots]
    for t, z in enumerate([0, 2, 4, 6, 7]):
        assert (timeids[idx[:, z], 0] == rows[:, t + 1]).all()
    grid = data["packed"][timeids[:, 0], timeids[:, 1]]
    tiles = grid[idx[:, :, None], slots].copy()
    tiles[:, 6, 10] = 255
    src = rows[:, 0]
    t0 = rows[:, 1]
    pos = data["pos"][t0, src].astype(int)
    dest = data["pos"][timeids[idx, 0], src[:, None]].astype(int)
    offsets = np.stack([slots // 9 - 3, slots % 9 - 4], -1)
    coord = dest[:, :, None, :] + offsets
    for a, b in [(0, 6), (1, 2), (1, 4), (3, 5), (5, 7)]:
        assert (coord[:, a] == coord[:, b]).all()
    assert (abs(coord[:, 0, 0, 1] - coord[:, 3, 0, 1]) == 12).all()
    assert (abs(coord[:, 1, :, 1] - dest[:, 6, None, 1]) > 4).all()
    assert ((rows[:, 3] - rows[:, 2] == 0) | (rows[:, 3] - rows[:, 2] >= 5)).all()
    assert (rows[:, 4] - rows[:, 3] >= 9).all() and (rows[:, 5] > rows[:, 4]).all()
    assert (pos == rows[:, 9:11]).all()
    temp = RUN / f"features{i}.part.npz"
    np.savez(
        temp,
        rows=rows,
        sensory=feat,
        lights=lamp[idx],
        grid=tiles,
        indices=idx,
        slots=slots,
        illumination=data["light"][timeids[idx, 0], src[:, None]],
        group=np.full(len(rows), i),
    )
    temp.replace(RUN / f"features{i}.npz")
    print("saved", i, len(rows), "worlds", len(np.unique(rows[:, 0])), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    ck = torch.load(CK, weights_only=False, map_location="cpu", mmap=True)
    v = M.Perception(ck["cfg"]).eval()
    v.load_state_dict(
        {k.split("perception.", 1)[1]: a for k, a in ck["model"].items() if k.startswith("perception.")}
    )
    for i in range(7):
        if not (RUN / f"features{i}.npz").exists():
            run(i, v)
