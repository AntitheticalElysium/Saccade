"""AP1-P v2, the Pac-Man demo world on corpus v2 (PLAN.md; the user, 12-04): 6 updates per frame, players pressing the
next turn early, 45 / 40 / 15 planner / human-like / walker (20261204_pacman_corpus_v2/PLAN.md). The world test
(20261204_ap1p_world_test RESULTS.md) traced AP1-P's random turns to the data (the key carries 0.32 bits per transition
against Craftax's 1.41), not to resolution, sampling or the look.

AP1-P's recipe (20261203_ap1_pacman/train.py) with only the corpus changed (the reward support [-0.9, 5,010], the
game's fruit range, holds corpus v2: its largest per-frame reward is 3,000, as in v1). The eye:
AP1-P's uniform looks, a stand-in until the eye's drive is settled (the user, 12-04: likely integrated into tonight's
run). The display is not the recipe's concern: a renderer fitted afterwards on the frozen world (the world test's
decoder.py), outside the canonical recipe. Same flags as AP1-P's train.py.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261204_ap1_pacman_v2.train OUT
"""
import argparse
import copy
import importlib
import os
from pathlib import Path

from saccade import train as TR

HERE = Path(__file__).resolve().parent
AP1P = importlib.import_module("artifacts.experiments.20261203_ap1_pacman.train")
WORLD_SEED, FRAMES, PIECE = AP1P.WORLD_SEED, AP1P.FRAMES, AP1P.PIECE     # AP1-P's seed, budget (12.8 M frames) and pieces


def recipe():
    cfg = AP1P.check_recipe(AP1P.recipe())
    cfg["data"]["corpus"] = "artifacts/pacman_v2"                        # corpus v2 (the user, 12-04)
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run")
    return cfg


def check_recipe(cfg):
    """Everything else is AP1-P's: only the declared keys differ."""
    base, same = AP1P.recipe(), copy.deepcopy(cfg)
    same["data"]["corpus"], same["p1"]["out_dir"] = base["data"]["corpus"], base["p1"]["out_dir"]
    assert same == base and cfg == recipe(), "AP1-P v2 differs from AP1-P beyond the declared changes"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-checkpoints", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    TR.p1(check_recipe(recipe()), WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=not args.no_checkpoints)


if __name__ == "__main__":
    main()
