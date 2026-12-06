"""GPU smoke of the fine-tune arm through the real entry point (PLAN.md, before launch).
  start:  the start checkpoint from v4's ckpt_10, then N updates of the recipe (the eye fitting in shadow, CAER on),
          per-update losses, seconds and peak memory
  cycle:  a smoke-only eye (bootstrap after 32 sites, a checkpoint after 12 updates): its head fits, the checkpoint
          runs the evaluator and publishes if the evidence allows (otherwise a smoke-only forced publication exercises
          the active rung), then active updates, then an interrupted run resumed from latest.pt
MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261207_ap1p4_finetune.smoke MODE OUT"""
import argparse
import copy
import importlib
import json
from pathlib import Path

import torch

from saccade import predictive_eye as PE, train as TR

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
CE = FT.CE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("start", "cycle"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=8)
    args = ap.parse_args()
    cfg = FT.check_recipe(FT.recipe())
    CE.install(FT.SOURCES, cfg["record"]["denoiser_noise"])
    TR.lr_factor = FT.lr_factor
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "start":
        FT.start(cfg, args.out)
        TR.p1(cfg, FT.WORLD_SEED, args.out, updates=7813 + args.updates, steps=FT.STEPS, checkpoints=False, log_every=1,
              evaluate_eye=CE.evaluate)
        return
    cfg = copy.deepcopy(cfg)
    cfg["fixation"]["predictive_eye"].update(bootstrap_sites=32, replay_sites=64, bootstrap_steps=50)
    cfg["p1"]["checkpoint_every_fraction"] = 12 * FT.FRAMES_PER_UPDATE / cfg["p1"]["frames"]
    cfg["p1"]["monitor"]["windows"] = 6
    FT.start(cfg, args.out)
    forced = {"n": 0}

    def evaluate(model, controller, episodes):
        bounds = CE.evaluate(model, controller, episodes)
        if bounds["visual_lower"] <= 0 or bounds["rare_reward_lower"] < 0:   # smoke only: exercise the active rung
            forced["n"] += 1
            print("smoke: evidence", bounds, "insufficient; forcing publication to exercise the active path", flush=True)
            return {"visual_lower": 1.0, "rare_reward_lower": 1.0}
        return bounds
    every = 12 * FT.FRAMES_PER_UPDATE                                    # checkpoints at multiples of 12,288 frames:
    first = 7813 + (12802048 // every + 2) * every // FT.FRAMES_PER_UPDATE - 12802048 // FT.FRAMES_PER_UPDATE   # the second
    TR.p1(cfg, FT.WORLD_SEED, args.out, updates=first + 4, steps=FT.STEPS, log_every=1, evaluate_eye=evaluate)
    ck = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=False)
    eye = ck["fixation_controller"]
    print("after the checkpoint:", {k: eye[k] for k in ("initialized", "rung", "version", "served_version", "labelled", "updates")},
          "state", ck["state"], "forced", forced["n"], flush=True)
    assert eye["initialized"] and eye["rung"] >= 1 and set(ck["record"]) == {"raw", "capped"}
    TR.p1(cfg, FT.WORLD_SEED, args.out, updates=first + 6, steps=FT.STEPS, log_every=1, evaluate_eye=evaluate)
    rows = [json.loads(l) for l in (args.out / "predictive_gaze.jsonl").read_text().splitlines()]
    print("eye log tail", rows[-3:], flush=True)
    print("cycle passed", flush=True)


if __name__ == "__main__":
    main()
