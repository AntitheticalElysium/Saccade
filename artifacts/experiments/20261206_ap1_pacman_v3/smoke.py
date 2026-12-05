"""GPU smoke and timing of the v3 arm (PLAN.md, before launch), without the branch store (not built yet).
  plain:   4 updates of the recipe, losses logged per update (update 1 against v2's same-seed update 1)
  resume:  bootstrap teachers from update 0, a 4,096-frame budget with a checkpoint and the v3 monitor at its half,
           2 updates then a resumed third (the carried dict, the monitor and the teachers through the real entry point)
  timing:  N updates at S steps, bootstrap from update 0 when --teachers (both shapes' teacher cost)
MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v3.smoke MODE OUT"""
import argparse
import importlib
from pathlib import Path

import torch

from saccade import train as TR

V3 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("plain", "resume", "timing"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--teachers", action="store_true")
    args = ap.parse_args()
    cfg = V3.check_recipe(V3.recipe(False), False)
    V3.NR.install(V3.SOURCES)
    if args.mode == "plain":
        TR.p1(cfg, V3.WORLD_SEED, args.out, updates=4, checkpoints=False, log_every=1)
    elif args.mode == "resume":
        cfg["p1"].update(frames=4096, checkpoint_every_fraction=.5)
        cfg["p1"]["monitor"]["windows"] = 6
        cfg["edm"]["shortcut"]["bootstrap_start"] = 0
        TR.p1(cfg, V3.WORLD_SEED, args.out, updates=2, log_every=1)
        TR.p1(cfg, V3.WORLD_SEED, args.out, updates=3, log_every=1)
        ck = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["state"]["update"] == 3 and set(ck["record"]) == {"raw", "noisy", *V3.NR.PARTS, *V3.NR.LEVELS}
        assert all(torch.isfinite(v.float()).all() for v in ck["record"].values())
        assert not torch.equal(ck["record"]["raw"], ck["record"]["noisy"])
        print("resume passed", ck["state"], sorted(ck["provenance"]["source_sha256"]), flush=True)
    else:
        if args.teachers:
            cfg["edm"]["shortcut"]["bootstrap_start"] = 0
        TR.p1(cfg, V3.WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=False, log_every=5)


if __name__ == "__main__":
    main()
