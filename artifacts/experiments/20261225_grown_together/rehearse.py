"""The run, shortened: the real trainer at full size on the real games, from nothing, long enough for the memories to fill up (a world lasts 1,000 to 2,520 steps, an update 64).
What it must show: that everything happens once (two organs joining, the eye's release, a checkpoint, the monitor, a second life from that
checkpoint) and what it costs. It says nothing about learning, and is thrown away.

    NEW=1 ./run.sh craftax|maze rehearse.py OUT [UPDATES] [stop]     # stop: end at the checkpoint, at half-way; the same command without it goes on from there
"""
import json, sys, time
from pathlib import Path

import torch

from saccade import train as TR

out, updates, stop = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60, "stop" in sys.argv
cfg, frames = TR.load_cfg(), 1024
cfg["p1"]["frames"], cfg["p1"]["checkpoint_every_fraction"] = 10 * updates * frames, .05      # a checkpoint half-way; all of it in the first half's chunks of 64 steps
cfg["optimizer"]["warmup_frames"] = updates * frames
cfg["memory"]["asking"]["late"] = {n: updates * frames * 2 // 3 for n in cfg["memory"]["asking"]["late"]}
cfg["fixation"]["predictive_eye"] |= dict(label_after_frames=4 * frames, label_interval=frames, bootstrap_sites=128)      # (so that the eye has a head to release)
tic = time.time()
TR.p1(cfg, 1, out, updates=updates // 2 if stop else updates, log_every=5)
rows = [json.loads(l) for l in open(out / "log.jsonl")]
own = [r for r in rows if "g1" in r]
print(f"{time.time() - tic:.0f} s in all; seconds per update, five by five: {[round(r['sec_per_update'], 2) for r in own]}; peak {own[-1]['peak_gib']:.2f} GiB allocated, "
      f"{torch.cuda.max_memory_reserved() / 2 ** 30:.2f} reserved; checkpoint {max(p.stat().st_size for p in out.glob('*.pt')) / 2 ** 30:.2f} GiB")
