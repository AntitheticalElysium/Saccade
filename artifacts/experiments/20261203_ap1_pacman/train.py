"""AP1-P, the Pac-Man demo world (PLAN.md): P1.5's recipe plus everything AP1 adds that is built (the past-glimpse
route, decision 1; the four-store place memory, decision 6), on the Pac-Man corpus at 32 px cells. The eye stays P1.5's
chooser (the user, 12-03: the eye is undecided, keep it the same). From scratch; resumable; --updates stops early,
--steps fixes the chunk length; benchmarks only: --bootstrap-now starts the self-consistency rows at update 0,
--no-fovea-checkpoint stores the fovea's activations, --frames sets the budget (and so where checkpoints fall).

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261203_ap1_pacman.train OUT
"""
import argparse
import copy
import importlib
import os
from pathlib import Path

from saccade import train as TR

HERE = Path(__file__).resolve().parent
P15 = importlib.import_module("artifacts.experiments.20261116_p15.train")
WORLD_SEED = P15.WORLD_SEED
FRAMES = 12_800_000                       # PLAN.md "Budget" (proposed, the user decides): 11.7 passes, ~13.3 h measured
PIECE = 64                                # PLAN.md "The fovea at 32 px": frames per recomputed fovea piece


def recipe():
    cfg = P15.check_recipe(P15.recipe())
    m0 = TR.load_cfg()
    cfg["denoiser"]["past_glimpses"] = m0["denoiser"]["past_glimpses"]  # AGENT.md decision 1 (the user, 12-03)
    cfg["memory"] = dict(m0["memory"], sensor="artifacts/pacman_v1/sensor")   # decision 6 (four stores, 12-03); the
    cfg["data"].update(corpus="artifacts/pacman_v1", actions=5,         # sensor: a fixed camera's zero motion
                       accumulate_at_64=4, accumulate_at_256=16)        # memory only (P1-F4's rule for the 6 GB card): at
                                                                        # 32 px, 576 frames per microbatch ran out of memory
    cfg["perception"]["cell"] = 32                                      # 288 x 288 = 9 x 9 cells of 32 px (pacman PLAN 2)
    cfg["perception"]["fovea"]["checkpoint"] = PIECE                    # the user 12-03: checkpointing, not a new stem
    cfg["heads"]["reward"]["support"] = [-0.9, 5010.0]                  # the corpus: 10 .. 5,000 (key) + 10 (a dot)
    cfg["fixation"]["chooser"]["encoding_batch"] = 128                  # memory only: 512 frames of 288 px are 1.5 GB
    cfg["p1"].update(frames=FRAMES, out_dir=str(HERE.relative_to(TR.ROOT) / "run"))
    return cfg


def check_recipe(cfg):
    """Everything else is P1.5's: only the declared keys differ, and m0.yaml's route and memory are taken as they are."""
    base, same = P15.recipe(), copy.deepcopy(cfg)
    same["denoiser"].pop("past_glimpses"), same.pop("memory"), same["perception"].pop("cell")
    same["perception"]["fovea"].pop("checkpoint")
    for k in ("corpus", "actions", "accumulate_at_64", "accumulate_at_256"):
        same["data"][k] = base["data"][k]
    same["heads"]["reward"]["support"] = base["heads"]["reward"]["support"]
    same["fixation"]["chooser"]["encoding_batch"] = base["fixation"]["chooser"]["encoding_batch"]
    for k in ("frames", "out_dir"):
        same["p1"][k] = base["p1"][k]
    assert same == base and cfg == recipe(), "AP1-P differs from P1.5 beyond the declared changes"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--bootstrap-now", action="store_true")
    ap.add_argument("--no-fovea-checkpoint", action="store_true")
    ap.add_argument("--frames", type=int)                                # a benchmark's budget: places a checkpoint early
    args = ap.parse_args()
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    cfg = check_recipe(recipe())
    if args.bootstrap_now or args.no_fovea_checkpoint or args.frames:   # benchmarks only (never a training run's recipe)
        assert args.updates and (args.no_checkpoints or args.frames)
        cfg = copy.deepcopy(cfg)
        cfg["p1"]["frames"] = args.frames or cfg["p1"]["frames"]
        cfg["edm"]["shortcut"]["bootstrap_start"] = 0 if args.bootstrap_now else cfg["edm"]["shortcut"]["bootstrap_start"]
        cfg["perception"]["fovea"]["checkpoint"] = None if args.no_fovea_checkpoint else PIECE
    TR.p1(cfg, WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=not args.no_checkpoints)


if __name__ == "__main__":
    main()
