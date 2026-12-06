"""AP1-P4's fine-tune (PLAN.md; the user, 12-07): v4 (20261206_ap1_pacman_v4, ckpt_10) continued 5,000 updates with soft
CAER and saccade's AP1 predictive eye, installed over saccade/ as an arm (caer_eye.py).

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261207_ap1p4_finetune.train OUT
      [--updates N] [--checkpoint-every U] [--no-checkpoints]
The first start writes OUT/latest.pt from v4's ckpt_10 (start()); later starts resume it."""
import argparse
import copy
import importlib
import json
import os
from pathlib import Path

import torch

from saccade import model as M, predictive_eye as PE, train as TR

HERE = Path(__file__).resolve().parent
CE = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.caer_eye")
V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.train")
SOURCE = V4.HERE / "run" / "world" / "ckpt_10.pt"
WORLD_SEED = V4.WORLD_SEED
UPDATES = 5000                                                           # the user, 12-06: "5k or so"
STEPS = 64                                                               # 64-step chunks (PLAN.md: 256 with CAER is ~3x the time)
FRAMES_PER_UPDATE = 1024                                                 # 16 streams x 64 new frames
CHECKPOINT_UPDATES = 500                                                 # the CAER-transfer readings (PLAN.md)
LR_FACTOR = 0.5                                                          # the CAER pilots' rate: 5e-5 (encoder 1.5e-5)
CAER = {"tau_s": 0.5, "dropout": 0.1, "floor": 0.1}                      # soft CAER (pilot.py arm caer)
SOURCES = tuple(str(p.relative_to(TR.ROOT)) for p in (HERE / "caer_eye.py", HERE / "train.py", Path(V4.CR.__file__)))


def recipe():
    """v4's recipe, plus the AP1 predictive eye (predictive_eye.recipe, unchanged), soft CAER, and the fine-tune's frame
    budget and checkpoint spacing."""
    cfg = PE.recipe(V4.check_recipe(V4.recipe()))
    cfg["caer"] = dict(CAER)
    start = 12_802_048                                                   # v4's frames at ckpt_10
    cfg["p1"]["frames"] = start + UPDATES * FRAMES_PER_UPDATE
    cfg["p1"]["checkpoint_every_fraction"] = CHECKPOINT_UPDATES * FRAMES_PER_UPDATE / cfg["p1"]["frames"]
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run")
    return cfg


def check_recipe(cfg):
    """Everything else is v4's: only the declared keys differ."""
    base, same = V4.recipe(), copy.deepcopy(cfg)
    assert same.pop("caer") == CAER and same["fixation"] == PE.recipe(base)["fixation"]
    same["fixation"] = base["fixation"]
    for key in ("frames", "checkpoint_every_fraction", "out_dir"):
        same["p1"][key] = base["p1"][key]
    assert same == base and cfg == recipe(), "the fine-tune differs from v4 beyond the declared changes"
    return cfg


def lr_factor(frames, cfg):
    """0 until the eye's head has fitted in shadow (the world frozen: the agreed "fit on frozen v4 first"), then the
    CAER pilots' rate. The trainer reads it after the eye's prepare and before its learn, so the update in which the
    head initializes still steps at 0."""
    return LR_FACTOR if CE.EYE["controller"].initialized else 0.0


def start(cfg, out):
    """OUT/latest.pt from v4's ckpt_10. Continued: the weights, the optimizer (groups, moments, steps), the streams, Mamba's
    carry, the belief cache, both records, the RNG states. New: this recipe and identity, a fresh eye controller
    (uninitialized: it fits its head in shadow first), and the next checkpoint 500 updates on."""
    ck = torch.load(SOURCE, map_location="cpu", weights_only=False)
    assert ck["state"]["frames"] == 12_802_048 and ck["fixation_controller"] is None
    model = M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    every = cfg["p1"]["frames"] * cfg["p1"]["checkpoint_every_fraction"]
    nxt = int(ck["state"]["frames"] // every) + 1
    eye = PE.Controller(model, cfg, out, torch.device("cpu"), WORLD_SEED)
    ck.update(cfg=cfg, provenance=TR.run_provenance(cfg), fixation_controller=eye.state(),
              state=dict(ck["state"], next_ckpt=nxt))
    TR.atomic_checkpoint(ck, out / "latest.pt")
    lines = (SOURCE.parent / "log.jsonl").read_text().splitlines()      # v4's log (its monitors 1-10), then the numbers
    lines += [json.dumps({"checkpoint": k, "monitor": None, "no_checkpoint": "the fine-tune numbers checkpoints by "  # the
                          "its own spacing from frame 0; none exists at this number"}) for k in range(11, nxt)]   # trainer
    (out / "log.jsonl").write_text("\n".join(lines) + "\n")            # would otherwise backfill (TR.p1's done set)
    print("start written: v4 ckpt_10 at", ck["state"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--no-checkpoints", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    cfg = check_recipe(recipe())
    CE.install(SOURCES, cfg["record"]["denoiser_noise"])
    TR.lr_factor = lr_factor
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "latest.pt").exists():
        start(cfg, args.out)
    TR.p1(cfg, WORLD_SEED, args.out, updates=7813 + args.updates, steps=STEPS, checkpoints=not args.no_checkpoints,
          evaluate_eye=CE.evaluate)


if __name__ == "__main__":
    main()
