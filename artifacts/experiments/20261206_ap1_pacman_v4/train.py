"""AP1-P4 (PLAN.md; the user, 12-06 evening): AP1-P v2's recipe with two declared changes, installed over saccade/ as an
arm: corpus v4 (Codex's fresh Pac-Man corpus, artifacts/pacman_support_v4, with its own split) and the denoiser's
record written at noise amplitude 1/16 (capped_record.py). Uniform looks, as v2.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.train OUT
      [--updates N] [--steps S] [--no-checkpoints]
"""
import argparse
import copy
import importlib
import os
from pathlib import Path

from saccade import train as TR

HERE = Path(__file__).resolve().parent
CR = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.capped_record")
V2 = importlib.import_module("artifacts.experiments.20261204_ap1_pacman_v2.train")
WORLD_SEED = V2.WORLD_SEED                                               # v2's seed and budget (12.8 M frames)
CORPUS = "artifacts/pacman_support_v4"                                   # Codex's corpus v4 (20261206_pacman_production)
CAP = 1 / 16                                                             # PLAN.md 1 (Codex's measured first-write error)
SOURCES = tuple(str((HERE / f).relative_to(TR.ROOT)) for f in ("capped_record.py", "train.py"))


def recipe():
    cfg = V2.check_recipe(V2.recipe())
    cfg["data"]["corpus"] = CORPUS                                       # PLAN.md 2
    cfg["data"]["monitor_fraction"] = 0.0                                # v4 carries its own monitor split (loader_options.json)
    cfg["record"]["denoiser_noise"] = CAP                                # PLAN.md 1
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run")
    return cfg


def check_recipe(cfg):
    """Everything else is v2's: only the declared keys differ."""
    base, same = V2.recipe(), copy.deepcopy(cfg)
    del same["record"]["denoiser_noise"]
    for key in ("corpus", "monitor_fraction"):
        same["data"][key] = base["data"][key]
    same["p1"]["out_dir"] = base["p1"]["out_dir"]
    assert same == base and cfg == recipe(), "AP1-P4 differs from v2 beyond the declared changes"
    assert (TR.ROOT / CORPUS / "manifest.json").exists(), "corpus v4 is missing"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-checkpoints", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    cfg = check_recipe(recipe())
    CR.install(SOURCES)
    TR.p1(cfg, WORLD_SEED, args.out, updates=args.updates, steps=args.steps, checkpoints=not args.no_checkpoints)


if __name__ == "__main__":
    main()
