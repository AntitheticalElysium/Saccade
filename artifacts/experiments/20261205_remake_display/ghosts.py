"""Refit the display's ghost readers (the user, 12-05): the four ghosts by colour and the frightened ones, read off one
frame's periphery tokens (AP1-P v2's perception, cached by the world test) and labelled by the world test's pixel judge.

One small transformer over the 81 tokens of the current frame, two heads:
- per named ghost: a cell (or absent) and its offset in the cell, as the reader it replaces;
- frightened ghosts (no identity): a heatmap on the 8 px tile grid with offsets, peaks kept by a 3 x 3 maximum
  (CenterNet, Zhou et al. 2019).
The current frame only: a reader that leaned on the previous frame would keep a ghost the dream had dropped.
Thresholds minimise misses plus false appearances (a display shows both) on held-out TRAIN games; DEV is reported.
CPU only: python -m artifacts.experiments.20261205_remake_display.ghosts"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D
from artifacts.pacman_display.readers import ARCHIVE, GhostReader, ghost_read

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
BASE = HERE.parent / "20261205_state_display" / "run" / "display_detail.pt"
CFG = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
NAMES = ("blinky", "pinky", "inky", "clyde")


SPLITS = {}


def episode_labels(args):
    """One episode's frames -> each named ghost's largest blob centre [T + 1, 4, 2] and up to 4 frightened blob centres
    [T + 1, 4, 2] (NaN when absent), in observation pixels."""
    import importlib
    split, i = args
    J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
    if not SPLITS:
        SPLITS.update(D.load_split(CFG))
    ep = SPLITS[split][i]
    named, scared = np.full((ep.T + 1, 4, 2), np.nan, np.float32), np.full((ep.T + 1, 4, 2), np.nan, np.float32)
    for a in range(0, ep.T + 1, 256):
        frames = D.frames_of(ep, a, min(a + 255, ep.T))
        for t, f in enumerate(frames, a):
            x = f[24:272, J.PAD:J.PAD + 224]
            for k, name in enumerate(NAMES):
                b = J.blobs(J.near(x, J.COLOURS[name], J.TOL[name]), J.MIN_AREA[name], J.PAD, 24)
                if b:
                    named[t, k] = max(b, key=lambda q: q[2])[:2]
            b = sorted(J.blobs(J.near(x, J.COLOURS["scared"], J.TOL["scared"]), J.MIN_AREA["scared"], J.PAD, 24),
                       key=lambda q: -q[2])[:4]
            for k, q in enumerate(b):
                scared[t, k] = q[:2]
    return named, scared


def labels(split, name, episodes):
    path = RUN / f"ghost_labels_{name}.npz"
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z["episodes"], episodes):
                return z["named"], z["scared"]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(episode_labels, [(split, int(i)) for i in episodes]))
    named, scared = (np.concatenate(z) for z in zip(*out))
    np.savez_compressed(path, named=named, scared=scared, episodes=episodes)
    return named, scared


def tokens(split, episodes):
    with np.load(ARCHIVE / f"tokens_{split}.npz") as z:
        P, offsets = z["P"], z["offsets"]
    rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in episodes])
    owner = np.concatenate([np.full(offsets[i + 1] - offsets[i], i) for i in episodes])
    return torch.from_numpy(P[rows]), owner


def targets(named, scared):
    """Named: cell index (81 = absent) and offset in the cell; frightened: tile map [36, 36] and offsets."""
    cell = np.where(np.isnan(named[..., 0]), 81, (named[..., 1] // 32).clip(0, 8) * 9 + (named[..., 0] // 32).clip(0, 8))
    offset = np.nan_to_num(named % 32 / 32)
    tile = np.zeros((len(scared), 36, 36), np.float32)
    toff = np.zeros((len(scared), 2, 36, 36), np.float32)
    n, k = np.nonzero(~np.isnan(scared[..., 0]))
    tx, ty = (scared[n, k, 0] // 8).astype(int).clip(0, 35), (scared[n, k, 1] // 8).astype(int).clip(0, 35)
    tile[n, ty, tx] = 1
    toff[n, :, ty, tx] = np.stack([scared[n, k, 0] % 8 / 8, scared[n, k, 1] % 8 / 8], -1)
    return [torch.from_numpy(np.ascontiguousarray(a)) for a in (cell.astype(np.int64), offset, tile, toff)]


def loss(net, p, cell, offset, tile, toff):
    logits, offs, heat, hoff = net(p)
    named = F.cross_entropy(logits.flatten(0, 1), cell.flatten())
    here = cell.clamp(max=80)
    picked = offs.gather(2, here[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    present = (cell < 81)[..., None]
    named_off = (F.l1_loss(picked, offset, reduction="none") * present).sum() / present.sum().clamp(min=1)
    pos = tile.sum().clamp(min=1)
    frightened = F.binary_cross_entropy_with_logits(heat, tile, pos_weight=torch.tensor(20.), reduction="sum") / pos
    fright_off = (F.l1_loss(hoff, toff, reduction="none") * tile[:, None]).sum() / pos
    return named + named_off + .1 * frightened + fright_off


def fit(p, target, steps=6000, batch=256, seed=1205):
    torch.manual_seed(seed)
    net = GhostReader()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        i = torch.from_numpy(rng.integers(len(p), size=batch))
        l = loss(net, p[i].float(), *(t[i] for t in target))
        opt.zero_grad(), l.backward(), opt.step(), sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {l.item():.4f}", flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, p):
    out = [net(x.float()) for x in p.split(1024)]
    return [torch.cat(z) for z in zip(*out)]


def read(pred, named_threshold, fright_threshold):
    xy, fright = ghost_read(pred, named_threshold, fright_threshold)
    return xy.numpy(), fright


def score(xy, fright, named, scared):
    """Per named ghost: frames missed (on screen, not shown within 8 px), false (shown where none is) and misplaced
    (shown more than 8 px off); frightened: the count agrees, and shown ghosts within 8 px of a real one."""
    out = {}
    for k, name in enumerate(NAMES):
        real, shown = ~np.isnan(named[:, k, 0]), ~np.isnan(xy[:, k, 0])
        d = np.hypot((xy[:, k, 0] - named[:, k, 0] + 112) % 224 - 112, xy[:, k, 1] - named[:, k, 1])
        out[name] = dict(on_screen=int(real.sum()), missed=float((real & ~shown).sum() / real.sum()),
                         false=float((shown & ~real).sum() / max((~real).sum(), 1)),
                         misplaced=float((real & shown & (d > 8)).sum() / real.sum()),
                         errors_per_frame=float(((real != shown) | (real & shown & (d > 8))).mean()))
    count = np.array([len(f) for f in fright])
    rc = (~np.isnan(scared[..., 0])).sum(1)
    near = [all(np.hypot(*(np.array(q) - scared[i][~np.isnan(scared[i, :, 0])]).T).min(initial=99) <= 8 for q in f)
            for i, f in enumerate(fright)]
    out["frightened"] = dict(frames_with=int((rc > 0).sum()), count_agrees=float((count == rc).mean()),
                             count_agrees_when_present=float((count[rc > 0] == rc[rc > 0]).mean()),
                             shown_where_none=float((count[rc == 0] > 0).mean()),
                             shown_within_8px=float(np.mean([n for n, c in zip(near, count) if c])))
    out["errors_per_frame"] = float(sum(out[n]["errors_per_frame"] for n in NAMES) + (count != rc).mean())
    return out


def calibrate(pred, named, scared):
    """The thresholds with the fewest display errors: named ghosts each on its own, frightened by count."""
    best_named = []
    for k in range(4):
        part = [pred[0][:, k:k + 1], pred[1][:, k:k + 1], pred[2], pred[3]]
        errs = {}
        for th in np.linspace(0, .9, 19):
            xy, _ = read(part, th, 1.)
            real, shown = ~np.isnan(named[:, k, 0]), ~np.isnan(xy[:, 0, 0])
            d = np.hypot((xy[:, 0, 0] - named[:, k, 0] + 112) % 224 - 112, xy[:, 0, 1] - named[:, k, 1])
            errs[float(th)] = float(((real != shown) | (real & shown & (d > 8))).mean())
        best_named.append(min(errs, key=errs.get))
    rc = (~np.isnan(scared[..., 0])).sum(1)
    fr = {float(th): float((np.array([len(f) for f in read(pred, 1., th)[1]]) != rc).mean()) for th in np.linspace(.2, .95, 16)}
    return torch.tensor(best_named), min(fr, key=fr.get)


def main():
    torch.set_num_threads(6)
    split = D.load_split(CFG)
    with np.load(ARCHIVE / "tokens_train.npz") as z:
        n_train = len(z["offsets"]) - 1
    with np.load(ARCHIVE / "tokens_dev.npz") as z:
        n_dev = len(z["offsets"]) - 1
    train_eps = np.arange(n_train)
    cal_eps = train_eps[train_eps % 5 == 0]
    fit_eps = train_eps[train_eps % 5 != 0]
    dev_eps = np.random.default_rng(1205).choice(n_dev, 40, replace=False)
    dev_eps.sort()
    data = {}
    for name, sp, eps in (("fit", "train", fit_eps), ("cal", "train", cal_eps), ("dev", "dev", dev_eps)):
        named, scared = labels(sp, name, eps)
        p, _ = tokens(sp, eps)
        assert len(p) == len(named), (name, len(p), len(named))
        data[name] = (p, named, scared)
        print(name, len(p), "frames", flush=True)
    net = fit(data["fit"][0], targets(*data["fit"][1:]))
    pred = predict(net, data["cal"][0])
    named_th, fright_th = calibrate(pred, *data["cal"][1:])
    report = {"thresholds": {"named": named_th.tolist(), "frightened": fright_th}}
    for name in ("cal", "dev"):
        xy, fright = read(predict(net, data[name][0]), named_th, fright_th)
        report[name] = score(xy, fright, *data[name][1:])
    old = torch.load(BASE, map_location="cpu", weights_only=True)
    old.update(ghosts=net.state_dict(), ghost_thresholds=torch.cat([named_th, torch.tensor([fright_th])]))
    torch.save(old, RUN / "display_ghosts.pt")
    (RUN / "ghosts.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
