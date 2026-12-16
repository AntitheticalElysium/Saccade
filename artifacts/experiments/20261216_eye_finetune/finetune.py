"""AP1 world 1, checkpoint 6 -> 7 with one change to the eye's own training (the world's recipe untouched).

Arms (one change each, from the exact training state saved at checkpoint 6, optimizer moments included):
- control: none. It first checks that resuming reproduces the original run; if it does, the original 6 -> 7 interval
  is the control and the full control is not rerun.
- slow: the eye's learning rate after its first release is a quarter (2e-4 -> 5e-5; Codex's 20261216_ap1_stability
  "quarter rate" pilot).
- refresh: the 608-site rehearsal anchor is re-scored by the checkpoint-6 world, features and labels, all 49 windows
  (Codex's reconstruction of the same sites, 20261216_ap1_stability/run/dense6_*). The normalization stays as trained.

During 6 -> 7 every arm serves the same released eye (v3521) and the candidate never acts, so the world's data and
updates do not depend on the arm. The checkpoint-7 release is evaluated offline (evaluate.py), so it is skipped here.
The candidate is saved every 25 versions for the drift readings.

    python -m artifacts.experiments.20261216_eye_finetune.finetune ARM [--updates N]
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import glob
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from saccade import predictive_eye as PE, train as T

SOURCE = T.ROOT / "artifacts/saccade_ap1/p1_world1"
BANK = T.ROOT / "artifacts/experiments/20261216_ap1_stability/run"
OUT = Path.home() / ".cache/saccade_eye_finetune"
CHANGED = ("saccade/model.py", "saccade/predictive_eye.py")   # 3434edcd's bit-identical route; the release procedure
END = 13750                                                  # checkpoint 7's update in the original log


def setup(arm):
    out = OUT / arm
    if (out / "latest.pt").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("predictive_gaze.bin", "predictive_gaze.jsonl"):      # load_state truncates both to checkpoint 6
        shutil.copy(SOURCE / name, out / name)
    rows = (SOURCE / "log.jsonl").read_text().splitlines()
    last = max(i for i, r in enumerate(rows) if json.loads(r).get("checkpoint") == 6 and "monitor" in json.loads(r))
    (out / "log.jsonl").write_text("\n".join(rows[: last + 1]) + "\n")
    shutil.copy(SOURCE / "ckpt_06.pt", out / "latest.pt")
    return out


def validate(ck, cfg, world_seed, provenance):
    saved = ck["provenance"]["source_sha256"]
    differ = sorted(k for k in set(saved) | set(provenance["source_sha256"]) if saved.get(k) != provenance["source_sha256"].get(k))
    if not set(differ) <= set(CHANGED):
        raise ValueError(f"Unexpected source changes since the checkpoint: {differ}")
    print("source digests taken from the checkpoint for", differ, flush=True)
    return VALIDATE(ck, cfg, world_seed, dict(provenance, source_sha256=saved))


VALIDATE, LOAD, FIT = T.validate_resume, PE.Controller.load_state, PE.Controller.fit


def patch(arm, out):
    T.validate_resume = validate
    heads = out / "heads"
    heads.mkdir(exist_ok=True)

    def load_state(self, state):
        LOAD(self, state)
        if arm == "slow":
            for g in self.opt.param_groups:
                g["lr"] = self.settings["lr"] / 4
        if arm == "refresh":
            fs = sorted(glob.glob(str(BANK / "dense6_*.npz")))
            x = torch.as_tensor(np.concatenate([np.load(f)["x"] for f in fs])).float()
            y = torch.as_tensor(np.concatenate([np.load(f)["y"] for f in fs])).float()
            if x.shape != self.anchor[0].shape or y.shape != self.anchor[1].shape:
                raise ValueError("The re-scored bank does not match the anchor's shape")
            self.anchor = (x, y)
        print(arm, "eye lr", self.opt.param_groups[0]["lr"], "anchor credit rms",
              self.anchor[1].sub(self.anchor[1].mean(1, keepdim=True)).square().mean((0, 1)).sqrt().tolist(), flush=True)
        torch.save(self.candidate.state_dict(), heads / f"v{self.version:05d}.pt")

    def fit(self, *args, **kw):
        loss = FIT(self, *args, **kw)
        if self.version % 25 == 0:
            torch.save(self.candidate.state_dict(), heads / f"v{self.version:05d}.pt")
        return loss

    def release(self, model, episodes, frames):
        print("release skipped: evaluated offline (evaluate.py)", frames, flush=True)

    PE.Controller.load_state, PE.Controller.fit, PE.Controller.release = load_state, fit, release


def main():
    a = argparse.ArgumentParser()
    a.add_argument("arm", choices=("control", "slow", "refresh"))
    a.add_argument("--updates", type=int, default=END)
    args = a.parse_args()
    out = setup(args.arm)
    patch(args.arm, out)
    T.p1(T.load_cfg(), 1, out, updates=args.updates)


if __name__ == "__main__":
    main()
