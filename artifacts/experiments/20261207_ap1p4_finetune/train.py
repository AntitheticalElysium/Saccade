"""Run the bounded soft-CAER transfer from v4, with the pre-fitted eye learning in shadow."""
import argparse
import copy
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from saccade import chooser as C, model as M, predictive_eye as PE, train as TR
from saccade.gaze_credit import Credit

HERE = Path(__file__).resolve().parent
CE = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.caer_eye")
V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.train")
SOURCE = V4.HERE / "run" / "world" / "ckpt_10.pt"
SOURCE_SHA = "93537b5853b414bb2707717849f739bde170b9a1b8fb9f5d56a6e4ddeab1a456"
SHADOW = HERE.parent / "20261207_ap1p4_review" / "run" / "shadow"
SHADOW_SHA = "c1db8c298292dc6db6cd10dc9e630503b41565aff7f104d0432be1a8ea2d563f"
SOURCE_FRAMES = 12_802_048
SOURCE_UPDATE = 7813
WORLD_SEED = V4.WORLD_SEED
UPDATES = 500
STEPS = 64
FRAMES_PER_UPDATE = 1024
CHECKPOINT_UPDATES = 250
LR_FACTOR = 0.5
CAER = {"tau_s": 0.5, "dropout": 0.1, "floor": 0.1}
SOURCES = tuple(str(p.relative_to(TR.ROOT)) for p in (HERE / "caer_eye.py", HERE / "train.py", Path(V4.CR.__file__)))


def checkpoint_grid(updates, checkpoint_updates):
    """Use the trainer's absolute grid with boundaries that fire on exact relative updates."""
    if updates <= 0 or checkpoint_updates <= 0 or updates % checkpoint_updates:
        raise ValueError("The transfer budget must be a positive multiple of the checkpoint interval")
    end = SOURCE_FRAMES + updates * FRAMES_PER_UPDATE
    last = round(end / (checkpoint_updates * FRAMES_PER_UPDATE))
    fraction = 1 / last
    if end * fraction * last > end:
        fraction = math.nextafter(fraction, 0.0)
    every = end * fraction
    first = int(SOURCE_FRAMES // every) + 1
    actual = [math.ceil((k * every - SOURCE_FRAMES) / FRAMES_PER_UPDATE) for k in range(first, last + 1)]
    expected = list(range(checkpoint_updates, updates + 1, checkpoint_updates))
    if actual != expected:
        raise ValueError(f"Unsupported budget/interval on the trainer grid: {actual} != {expected}")
    return end, fraction, first, last


def recipe(updates=UPDATES, checkpoint_updates=CHECKPOINT_UPDATES):
    cfg = PE.recipe(V4.check_recipe(V4.recipe()))
    cfg["caer"] = dict(CAER)
    end, fraction, first, last = checkpoint_grid(updates, checkpoint_updates)
    cfg["transfer"] = dict(updates=updates, checkpoint_updates=checkpoint_updates, first_checkpoint=first,
                           last_checkpoint=last, source_sha256=SOURCE_SHA, shadow_sha256=SHADOW_SHA,
                           acquisition="uniform_shadow")
    cfg["p1"]["frames"] = end
    cfg["p1"]["checkpoint_every_fraction"] = fraction
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run")
    return cfg


def check_recipe(cfg):
    base, same = V4.recipe(), copy.deepcopy(cfg)
    transfer = same.pop("transfer")
    assert same.pop("caer") == CAER and same["fixation"] == PE.recipe(base)["fixation"]
    same["fixation"] = base["fixation"]
    for key in ("frames", "checkpoint_every_fraction", "out_dir"):
        same["p1"][key] = base["p1"][key]
    assert same == base and cfg == recipe(transfer["updates"], transfer["checkpoint_updates"])
    return cfg


class ShadowController(PE.Controller):
    """Reuse the canonical uniform trace and keep attaching fresh training credit at rung zero."""

    @torch.no_grad()
    def prepare(self, chunk, streams, carry, belief, record, frames, update):
        if not self.initialized or self.rung != 0:
            raise RuntimeError("The transfer requires the pre-fitted eye in shadow")
        super().prepare(chunk, streams, carry, belief, record, frames, update)
        _, trace, fit_seed = self.pending
        prefix = self.context
        observed = int(chunk["valid"][:, prefix:].sum())
        after = frames + observed
        start, interval = self.settings["label_after_frames"], self.settings["label_interval"]
        if max(0, after - start) // interval <= max(0, frames - start) // interval:
            return
        seed = self.seed * 1_000_003 + 17 * update
        sites = PE.select_sites(chunk, self.model, prefix, self.settings["sites"], np.random.default_rng(seed + 1))
        if not len(sites):
            return
        credit = Credit(chunk, sites, seed + 2, self.device, alternatives=4)
        prior = chunk["fixation"][:, prefix:]
        indices = (prior[..., 0] - 1) * 7 + (prior[..., 1] - 1)
        data = {k: torch.as_tensor(chunk[k], device=self.device)
                for k in ("frames", "prev_action", "first", "valid", "reward", "terminated", "action")}
        uniforms = (torch.as_tensor(indices, device=self.device, dtype=torch.float64) + .5) / len(C.CENTRES)
        choice, _ = self.rollout(data, prefix, carry, belief, record, uniforms,
                                 self.cfg["edm"]["shortcut"]["context_signal"], seed + 4, credit)
        if not np.array_equal(choice.cpu().numpy(), indices):
            raise RuntimeError("Shadow learning changed the uniform fixation tape")
        self.pending = credit, trace, fit_seed


def start(cfg, out):
    """Stage the source optimizer, stream and RNG exactly, with a fresh shadow trace."""
    if TR.file_sha256(SOURCE) != SOURCE_SHA or TR.file_sha256(SHADOW / "head.pt") != SHADOW_SHA:
        raise ValueError("The v4 checkpoint or frozen eye differs from the reviewed artifact")
    ck = torch.load(SOURCE, map_location="cpu", weights_only=False, mmap=True)
    assert ck["state"]["frames"] == SOURCE_FRAMES and ck["state"]["update"] == SOURCE_UPDATE
    assert ck["fixation_controller"] is None and ck["cfg"] == V4.recipe()
    eye = torch.load(SHADOW / "head.pt", map_location="cpu", weights_only=True)
    assert eye["settings"] == cfg["fixation"]["predictive_eye"] and eye["initialized"]
    eye.update(rung=0, served_version=0, last_validation_frame=-1, trace_rows=0, log_bytes=0)
    first = cfg["transfer"]["first_checkpoint"]
    ck.update(cfg=cfg, provenance=TR.run_provenance(cfg), fixation_controller=eye,
              state=dict(ck["state"], next_ckpt=first))
    log = out / "log.jsonl"
    if log.exists() and any("update" in json.loads(line) for line in log.read_text().splitlines()):
        raise RuntimeError("Transfer progress exists without a recoverable latest checkpoint")
    # The generic trainer backfills older monitor numbers. Record pre-transfer numbers before publishing latest.
    pending = log.with_suffix(".partial")
    pending.write_text("".join(
        json.dumps({"checkpoint": k, "monitor": None, "before_transfer": True}) + "\n" for k in range(1, first)
    ))
    pending.replace(log)
    TR.atomic_checkpoint(ck, out / "latest.pt")
    print("transfer source", ck["state"], "shadow eye version", eye["version"], "labels", eye["labelled"], flush=True)


def install(cfg):
    CE.install(SOURCES, cfg["record"]["denoiser_noise"])
    PE.Controller = ShadowController
    TR.lr_factor = lambda frames, recipe: LR_FACTOR


def run(cfg, out, stop_after=None, evaluate=True):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "latest.pt").exists():
        start(cfg, out)
    budget = cfg["transfer"]["updates"]

    def assess(model, controller, episodes):
        if evaluate and controller.trace_rows == budget * FRAMES_PER_UPDATE:
            CE.evaluate(model, controller, episodes)
        return None  # The veto stays in force for the entire steering comparison.

    return TR.p1(cfg, WORLD_SEED, out, updates=SOURCE_UPDATE + (budget if stop_after is None else stop_after),
                 steps=STEPS, evaluate_eye=assess)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_UPDATES)
    args = ap.parse_args()
    if os.environ.get("MAMBA_DETERMINISTIC") != "1":
        raise ValueError("Set MAMBA_DETERMINISTIC=1 for a resumable transfer")
    cfg = check_recipe(recipe(args.updates, args.checkpoint_every))
    install(cfg)
    run(cfg, args.out)


if __name__ == "__main__":
    main()
