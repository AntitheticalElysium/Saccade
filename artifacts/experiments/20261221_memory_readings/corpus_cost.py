"""Corpus design reading 4: what world length costs the denoiser's read. Data only. Mean number of earlier sightings each
world cell's read scans (same place, at least 5 frames old or from an earlier life), over the first L steps of the 312
law-study worlds and over the original one-life episodes, and AP1's hours from Codex's four measured seconds-per-update
points (20261221_memory_runtime/fast-price.json), linear in that number. Home is taken as clear: every life shares the
world's frame, as the new corpus will.

    PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261221_memory_readings/corpus_cost.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T

HERE = Path(__file__).resolve().parent
LAW = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
LENGTHS = [500, 1000, 2500, 5000]
UPDATES = (5000, 7500, 3125)                             # 64 steps with the eye in shadow, live, and 256 steps live
OVERHEAD = 59.0 / 60                                     # releases, monitors, loading, startup (Codex's RESULTS.md)

cfg = T.load_cfg()
st = torch.load(T.ROOT / cfg["memory"]["location"], map_location="cpu", weights_only=False)
loc = M.Location(cfg["memory"]["phases"])
loc.W.copy_(st["code"]["W"]), loc.psi.copy_(st["code"]["psi"]), loc.world.copy_(st["calib"]["world"])
loc.calibrate(cfg["memory"]["null_score"])
OFF = loc.offset[loc.world].numpy()


def scanned(pos, life):
    """Per step: earlier readable sightings per world cell."""
    n, S = len(pos), len(OFF)
    a = pos[:, None].astype(np.int64) + OFF[None] + 512
    key = (a[..., 0] * 1024 + a[..., 1]).ravel()
    order = np.argsort(key, kind="stable")
    ids, t = key[order] * (n + 1), np.repeat(np.arange(n), S)[order]
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(life) != 0], np.arange(n), 0))
    limit = np.maximum(np.arange(n) - 4, start)
    q = (key.reshape(n, S) * (n + 1))
    lo, hi = np.searchsorted(ids + t, q), np.searchsorted(ids + t, q + limit[:, None])
    return (hi - lo).mean(1)


worlds, eps = [], []
for g in range(28, 41):
    m = np.load(LAW / f"meta{g}.npz")
    for j in range(24):
        v = m["valid"][j]
        worlds.append((m["pos"][j][v].astype(int), m["life"][j][v]))
split = D.load_split(cfg)
s = D.Streams(split["train"][:400], 1, 8, seed=0, sensor=cfg["memory"]["sensor"])
lengths = [e.T + 1 for e in split["train"]]
seen = 0
rows = []
while len(eps) < 200:                                    # whole one-life episodes as the trainer streams them
    c = s.next(512)
    rows.append({k: c[k][0, 8:] for k in ("position", "episode", "valid")})
    ep = np.concatenate([r["episode"] for r in rows])
    ids = np.unique(ep)
    if len(ids) > 1:
        pos = np.concatenate([r["position"] for r in rows])
        for i in ids[:-1]:
            eps.append(scanned(pos[ep == i], np.zeros((ep == i).sum(), int)))
        keep = ep == ids[-1]
        rows = [dict(position=pos[keep], episode=ep[keep], valid=np.ones(keep.sum(), bool))]
one = np.concatenate(eps)
points = [p for pop in ("mixed", "persistent") for p in json.loads((HERE.parent / "20261221_memory_runtime/fast-price.json").read_text())[pop]]
fit = [np.polyfit([p["stages"][i]["candidates"] for p in points], [p["stages"][i]["mean"] for p in points], 1) for i in range(3)]
hours = lambda c: float(sum(n * np.polyval(f, c) for n, f in zip(UPDATES, fit)) / 3600 + OVERHEAD)
out = dict(one_life=dict(sightings=float(one.mean()), episodes=len(eps), mean_length=float(np.mean(lengths))),
           seconds_per_update_fit=[f.tolist() for f in fit], measured=[[p["stages"][2]["candidates"], p["stages"][2]["mean"]] for p in points], by_length={})
full = [scanned(p, l) for p, l in worlds]
for L in LENGTHS:
    per = np.array([f[:L].mean() for f in full])
    row = dict(sightings=float(per.mean()), p90_world=float(np.quantile(per, .9)), hours_persistent_only=hours(per.mean()))
    for share in (.25, .5, .75):
        row[f"hours_persistent_{share:g}"] = hours(share * per.mean() + (1 - share) * one.mean())
    out["by_length"][L] = row
(HERE / "corpus_cost.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
