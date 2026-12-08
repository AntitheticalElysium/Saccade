"""AP1-P v3 (PLAN.md; the user, 12-06): AP1-P v2's recipe with two declared changes, installed over saccade/ as an arm:
the denoiser's spatial record reads the same noisy history its attention reads (noisy_record.py; Diffusion Forcing),
and exact engine branches at TRAIN junctions make up 15.3% of training observations, 3.8% after their factual prefixes
(data.branches; Codex's store and mix). Uniform looks, as v2.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v3.train OUT
      [--updates N] [--steps S] [--no-checkpoints] [--no-branches (smoke only: the record change alone)]
"""
import argparse
import copy
import importlib
import os
from pathlib import Path

from saccade import train as TR

HERE = Path(__file__).resolve().parent
NR = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.noisy_record")
V2 = importlib.import_module("artifacts.experiments.20261204_ap1_pacman_v2.train")
WORLD_SEED = V2.WORLD_SEED                                               # v2's seed and budget (12.8 M frames)
BRANCHES = "artifacts/experiments/20261205_pacman_v3_data/run/train_store"   # Codex's store: 1,000 TRAIN junctions
SOURCES = tuple(str((HERE / f).relative_to(TR.ROOT)) for f in ("noisy_record.py", "train.py"))


def recipe(branches=True):
    cfg = V2.check_recipe(V2.recipe())
    cfg["record"]["noisy_denoiser"] = True                               # PLAN.md 1
    if branches:
        cfg["data"]["branches"] = {"corpus": BRANCHES, "repeat_native": 5, "repeat_branches": 3, "prefix": 48}   # PLAN.md 2
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run")
    return cfg


def check_recipe(cfg, branches=True):
    """Everything else is v2's: only the declared keys differ."""
    base, same = V2.recipe(), copy.deepcopy(cfg)
    del same["record"]["noisy_denoiser"]
    same["data"].pop("branches", None)
    same["p1"]["out_dir"] = base["p1"]["out_dir"]
    assert same == base and cfg == recipe(branches), "AP1-P v3 differs from v2 beyond the declared changes"
    if branches:
        assert (TR.ROOT / BRANCHES / "manifest.json").exists(), "the branch store is not built yet"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--no-branches", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    cfg = check_recipe(recipe(not args.no_branches), not args.no_branches)
    NR.install(SOURCES)
    if cfg["data"].get("branches"):
        print("branch shares", NR.shares(cfg), flush=True)
    TR.p1(cfg, WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=not args.no_checkpoints)


if __name__ == "__main__":
    main()
