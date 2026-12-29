"""Price phases excluded by the high-load stress test. No retained training output.
Only a small disposable execution test. No checkpoint, optimizer or serving state survives.
"""

from pathlib import Path
from unittest.mock import patch
import contextlib
import sys
import tempfile
import json
import time
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "20261227_ap16_mazes"))
from base import configuration, install, TR, torch, FAST  # noqa: E402


def run(name):
    cfg = configuration()
    count = 24 if name != "long_uniform" else 9
    warm = 8 if count == 24 else 4
    width = 256 if name == "long_uniform" else 64
    eye = cfg["fixation"]["predictive_eye"]
    steps = cfg["data"]["streams"] * width
    ctrl = contextlib.nullcontext()
    if name != "start":
        cfg["shortcut"]["bootstrap_start"] = 0
        cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 0)
        eye.update(label_after_frames=0, bootstrap_sites=32, bootstrap_steps=24)
        assert eye["label_interval"] == 4096
    if name == "middle":
        prior = TR.Controller.learn

        def activate(self, observed):
            prior(self, observed)
            if self.initialized and not self.served_version:
                self.published.load_state_dict(self.candidate.state_dict())
                self.served_version = self.version
                self.mixture.fill_(self.settings["learned_share"])

        ctrl = patch.object(TR.Controller, "learn", activate)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="maze-budget-check-") as tmp, ctrl, install(FAST):
        torch.cuda.reset_peak_memory_stats()
        wall = time.monotonic()
        TR.p1(cfg, 1, Path(tmp), updates=count, log_every=1, steps=width, checkpoints=False)
        trials = [json.loads(line) for line in (Path(tmp) / "log.jsonl").read_text().splitlines()]
        gazes = [json.loads(line) for line in (Path(tmp) / "predictive_gaze.jsonl").read_text().splitlines()]
        assert len(gazes) == len(trials) == count and trials[-1]["frames"] == count * steps
        prices = np.array([v["sec_per_update"] for v in trials])
        fractions = np.array([z["learned_fraction"] for z in gazes])
        assert np.allclose(fractions[warm:], 0.8 if name == "middle" else 0.0)
        result = dict(
            median=np.median(prices[warm:]),
            mean=prices[warm:].mean(),
            count=count,
            warmup=warm,
            seconds=prices,
            mixture=fractions,
            peak=max(v["peak_gib"] for v in trials),
            elapsed=time.monotonic() - wall,
            labels=gazes[-1]["labels"],
        )
        print("timed", name, result["median"], result["mean"], result["peak"], flush=True)
        (H / f"cost_{name}.json").write_text(
            json.dumps(result, indent=1, default=lambda v: v.tolist()) + "\n"
        )
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.868)
    for word in sys.argv[1:]:
        assert word in ("start", "middle", "long_uniform")
        run(word)
