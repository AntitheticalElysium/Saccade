"""Local evidence bearing on whether measured motion is dependable.
Input at i is computed after observing i. It cannot affect an earlier forecast.
All directions and distances are egocentric. There are no taps into the motion teacher here.
"""

import torch, numpy as np
import torch.nn.functional as F
import sys, time, json
from pathlib import Path
import walk_data as W
from walk_data import E, B, DECK, OUT, ROOT, RUN, turn, optics
from native import D
from instrument_check import variable

DIR = OUT / "interval"
DIR.mkdir(exist_ok=True)
EXTRA = (138, 139)
ALLOWED = (*E.FIT, *E.EARLY, *E.DEV, *range(130, 132), *range(136, 142))


def cue_error(rgb, depth, step):
    # Reproject the observed image into its immediate predecessor. Local geometry, not old matches.
    x = rgb.float() / 255.0
    n = len(x)
    target = x[1:]
    old = x[:-1]
    d = depth.view(n, 9, 9)
    ij, z = optics.grid(d[1:], step)
    valid = (z > 0.08) & (ij.abs() <= 1.0).all(-1) & (d[1:] < 25)
    src = torch.cat([old.transpose(1, 2).reshape(-1, 3, 9, 9), d[:-1, None].clamp(0.05, 100).log()], 1)
    rec = F.grid_sample(src, ij, padding_mode="border", align_corners=True)
    actual = target.transpose(1, 2).reshape(-1, 3, 9, 9)
    dr = (rec[:, 3] - z.clamp(0.05, 100).log()).abs()
    dc = (rec[:, :3] - actual).abs().mean(1)

    def pool(error):
        err = error.flatten(1).clamp(max=2)
        w = valid.flatten(1).float()
        mass = w.sum(-1).clamp_min(1.0)
        return [
            (err * w).sum(1) / mass,
            (err.square() * w).sum(1) / mass,
            ((err + 1.0e-5).log() * w).sum(1) / mass,
            ((err + 0.01).reciprocal() * w).sum(1) / mass,
        ]

    return torch.stack([valid.float().mean((1, 2)), *pool(dr), *pool(dc)], 1)


def local_sensor(pose, raw, action, source):
    t = torch.from_numpy(pose)
    step = torch.cat([optics.rot(t[1:, :2] - t[:-1, :2], -t[:-1, 2]), t[1:, 2:] - t[:-1, 2:]], 1)
    past = F.pad(step[:-1], (0, 0, 1, 0))
    control = F.one_hot(action.long(), 6).float()
    body = torch.cat([step, past, step - past, control, F.pad(control[:-1], (0, 0, 1, 0))], 1)
    rgb, dep = (torch.from_numpy(raw[k]) for k in ["rgb", source])
    view = cue_error(rgb, dep, step)
    seq = F.pad(torch.cat([body, view], -1), (0, 0, 1, 0))
    assert seq.isfinite().all() and seq.shape == (1001, 30)
    return seq


def inputs(g):
    assert g in ALLOWED
    raw = E.sensor(g)
    fields = D.shard("artifacts/maze_v2", g)
    action = torch.stack([v["actions_taken"] for v in fields])
    assert fields[0]["split"] not in ("final", "monitor")
    D.shard.cache_clear()
    return raw, action


def build(g, kinds=W.CONDITIONS):
    raw, act = inputs(g)
    for kind in kinds:
        dest = DIR / f"{g}-{kind}.pt"
        if dest.exists():
            continue
        path = RUN / f"{kind}-{g}.npz"
        pose = np.load(path)["pose"] if path.exists() else W.perceived(raw["pose"], g, kind)
        features = []
        for j in range(24):
            row = {k: v[j] for k, v in raw.items()}
            x = [local_sensor(pose[j], row, act[j], src) for src in W.SIGNALS]
            features.append(torch.stack(x))
        f = torch.stack(features)
        assert torch.equal(f[:, 0, :, :21], f[:, 1, :, :21])
        torch.save(f, dest.with_suffix(".partial"))
        dest.with_suffix(".partial").replace(dest)


def ready(g, condition):
    return torch.load(DIR / f"{g}-{condition}.pt", weights_only=True, map_location="cpu", mmap=True)


def run():
    start = time.monotonic()
    for g in ALLOWED:
        if g in EXTRA:
            continue
        kinds = W.CONDITIONS if g not in [136, 137] else W.CONDITIONS + ("medium", "slip_late", "good_late")
        build(g, kinds)
        print(g, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
