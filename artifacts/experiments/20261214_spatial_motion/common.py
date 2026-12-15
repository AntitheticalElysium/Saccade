"""Shared study fixtures. All training starts at an already trained four-store world."""

import json
from importlib import import_module
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
HIST = HERE.parent / "20261208_ap1_handoff_speed/run/trained_memory/native"
OLD = HERE.parent / "20261212_shared_dream_motion/run"
BANK = HERE.parent / "20261211_orthogonal_place/run"
PRIOR_PKG = "artifacts.experiments.20261212_shared_dream_motion."
SEEDS = (73034, 94673)


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def origin(seed):
    return BANK / f"train_ridge_{seed}_96_16"


def folder(seed, arm):
    return OUT / f"{seed}_{arm}"


def dump(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def motion_head(seed):
    prior = import_module(PRIOR_PKG + "motion").get_head()
    prior.load_state_dict(load(OLD / f"prior_ridge_{seed}.pt"))
    assert torch.count_nonzero(prior.scale) == 0
    return prior
