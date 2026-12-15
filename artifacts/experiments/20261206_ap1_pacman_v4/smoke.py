"""GPU smoke and timing of the AP1-P4 arm (PLAN.md, before launch).
  plain:    4 updates of the recipe through the real entry point, losses logged per update
  resume:   bootstrap teachers from update 0, a 4,096-frame budget with a checkpoint and the arm's monitor at its half,
            2 updates then a resumed third (the carried dict, the monitor and the teachers through the real entry point)
  timing:   N updates at S steps (bootstrap from update 0 with --teachers): seconds per update and peak memory
  monitor:  the arm's monitor at c = 0 against saccade's on v2's ckpt_10 (must be equal), and at c = 1/16
MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.smoke MODE OUT"""
import argparse
import copy
import importlib
from pathlib import Path

import torch

from saccade import data as D, train as TR
from artifacts.pacman_display.world import load_world

V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("plain", "resume", "timing", "monitor"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=6)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--teachers", action="store_true")
    args = ap.parse_args()
    cfg = V4.check_recipe(V4.recipe())
    if args.mode == "monitor":
        model, v2cfg = load_world(TR.ROOT / "artifacts/experiments/20261204_ap1_pacman_v2/run/world/ckpt_10.pt", torch.device("cuda"))
        eps = D.load_split(v2cfg)["monitor"]
        native = TR._monitor(model, v2cfg, eps, n_windows=12)
        V4.CR.install(V4.SOURCES)
        for c in (0.0, V4.CAP):
            c_cfg = copy.deepcopy(v2cfg)
            c_cfg["record"]["denoiser_noise"] = c
            ours = TR._monitor(model, c_cfg, eps, n_windows=12)
            print("cap", c, "g1", ours["g1"], "native", native["g1"], "equal" if ours["g1_by_level"] == native["g1_by_level"] else "differs",
                  flush=True)
            if c == 0:
                assert ours["g1_by_level"] == native["g1_by_level"], "the arm's monitor at c = 0 is not saccade's"
        return
    V4.CR.install(V4.SOURCES)
    if args.mode == "plain":
        TR.p1(cfg, V4.WORLD_SEED, args.out, updates=4, checkpoints=False, log_every=1)
    elif args.mode == "resume":
        cfg["p1"].update(frames=4096, checkpoint_every_fraction=.5)
        cfg["p1"]["monitor"]["windows"] = 6
        cfg["edm"]["shortcut"]["bootstrap_start"] = 0
        TR.p1(cfg, V4.WORLD_SEED, args.out, updates=2, log_every=1)
        TR.p1(cfg, V4.WORLD_SEED, args.out, updates=3, log_every=1)
        ck = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["state"]["update"] == 3 and set(ck["record"]) == {"raw", "capped"}
        assert all(torch.isfinite(v.float()).all() for v in ck["record"].values())
        assert not torch.equal(ck["record"]["raw"], ck["record"]["capped"])
        print("resume passed", ck["state"], sorted(ck["provenance"]["source_sha256"]), flush=True)
    else:
        if args.teachers:
            cfg["edm"]["shortcut"]["bootstrap_start"] = 0
        TR.p1(cfg, V4.WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=False, log_every=1)


if __name__ == "__main__":
    main()
