"""The whole maze run in miniature: training, checkpoints, the eye's release, the monitor, a stop and an exact resume.
    PYTHONPATH=<this folder> python -P miniature.py"""
import json, tempfile
from pathlib import Path

import torch

from saccade import data as D, predictive_eye as E, train as TR

cfg, split = TR.load_cfg(), D.load_split(TR.load_cfg())
train = (split["train"] or split["dev"])[:20]
D.load_split = lambda c: {**split, "train": train, "monitor": split["monitor"][:20]}
cfg["p1"]["frames"], cfg["p1"]["checkpoint_every_fraction"], cfg["p1"]["monitor"]["windows"] = 8 * 1024, 0.5, 20
cfg["optimizer"]["warmup_frames"] = 1024
cfg["fixation"]["predictive_eye"].update(label_after_frames=0, label_interval=1024, bootstrap_sites=32, bootstrap_steps=20, bootstrap_alternatives=4)
cfg["fixation"]["predictive_eye"]["release"].update(draws=2, bootstrap=200)
cfg["data"]["chunk_steps"] = [64, 128]
kept = [tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()]     # (/tmp is memory: nothing may stay there)
whole, parts = (Path(d.name) for d in kept)
a = TR.p1(cfg, 1, whole, log_every=1)
TR.p1(cfg, 1, parts, updates=5, log_every=1)                             # stopped after the first checkpoint
b = TR.p1(cfg, 1, parts, log_every=1)
gap = max(float((u - v).abs().max()) for u, v in zip(a.state_dict().values(), b.state_dict().values()) if u.is_floating_point())
rows = [json.loads(l) for l in (parts / "log.jsonl").read_text().splitlines()]
print("resumed against uninterrupted, largest weight difference:", gap)
print("monitors:", [(r["checkpoint"], round(r["monitor"]["g1"], 4), round(r["monitor"]["clock_error"], 5)) for r in rows if "monitor" in r])
assert gap < 1e-4, "a stopped run does not resume exactly"
assert sum("monitor" in r for r in rows) == 2, "a checkpoint without its monitor"
