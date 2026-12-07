"""Resume the completed 500-update uniform shadow block and finish 5,000 total updates."""
import argparse
import importlib
import json
import math
import traceback
from pathlib import Path
from time import perf_counter

import torch

from saccade import data as D, model as M, predictive_eye as PE, train as TR

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
Q = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.eye_qualification")
CE = FT.CE
HERE = Path(__file__).resolve().parent
SHADOW_UPDATES = 500
FULL_UPDATES = 5000
SPACING = 500
SHADOW_END = FT.SOURCE_UPDATE + SHADOW_UPDATES
SHADOW_FRAMES = FT.SOURCE_FRAMES + SHADOW_UPDATES * FT.FRAMES_PER_UPDATE
END = FT.SOURCE_UPDATE + FULL_UPDATES
BASE = PE.Controller
SOURCES = (*FT.SOURCES, *(str(p.relative_to(TR.ROOT)) for p in (Path(__file__), Path(Q.__file__))))


class JointController(FT.ShadowController):
    def prepare(self, *args, **kwargs):
        if self.rung:
            return BASE.prepare(self, *args, **kwargs)
        return super().prepare(*args, **kwargs)

    def publish(self, *, version, frames, **bounds):
        return Q.publish(self, version, frames, **bounds)


def checkpoint_grid():
    target = FT.SOURCE_FRAMES + FULL_UPDATES * FT.FRAMES_PER_UPDATE
    last = round(target / (SPACING * FT.FRAMES_PER_UPDATE))
    fraction = 1 / last
    if target * fraction * last > target:
        fraction = math.nextafter(fraction, 0.0)
    stride = target * fraction
    first = int(SHADOW_FRAMES // stride) + 1
    actual = [math.ceil((k * stride - FT.SOURCE_FRAMES) / FT.FRAMES_PER_UPDATE) for k in range(first, last + 1)]
    expected = list(range(SHADOW_UPDATES + SPACING, FULL_UPDATES + 1, SPACING))
    if actual != expected:
        raise ValueError(f"The full checkpoint grid fires at {actual}, expected {expected}")
    return target, fraction, first, last


def recipe(parent_digest):
    cfg = FT.check_recipe(FT.recipe())
    target, fraction, first, last = checkpoint_grid()
    cfg["transfer"].update(updates=FULL_UPDATES, checkpoint_updates=SPACING, first_checkpoint=first,
                           last_checkpoint=last, acquisition="guarded_after_500",
                           shadow_checkpoint_sha256=parent_digest, outcome_margin=Q.OUTCOME_MARGIN,
                           visual_margin=Q.VISUAL_MARGIN)
    cfg["p1"].update(frames=target, checkpoint_every_fraction=fraction,
                     out_dir=str(HERE.relative_to(TR.ROOT) / "run" / "full"))
    return cfg


def evaluate(model, controller, episodes):
    began = perf_counter()
    try:
        return Q.evaluate(model, controller, episodes, CE)
    except Exception as error:
        # Qualification is optional for the world budget. A failed check supplies no release evidence.
        traceback.print_exc()
        failure = dict(candidate=controller.version, seconds=perf_counter() - began,
                       error=f"{type(error).__name__}: {error}")
        with (controller.trace.parent / "eye_qualification_failures.jsonl").open("a") as stream:
            stream.write(json.dumps(failure) + "\n")
        print("eye qualification deferred", json.dumps(failure), flush=True)
    torch.cuda.empty_cache()
    return None


def install(cfg):
    CE.install(SOURCES, cfg["record"]["denoiser_noise"])
    PE.Controller = JointController
    TR.lr_factor = lambda frames, recipe: FT.LR_FACTOR


def read_source(parent):
    launch_cfg = FT.check_recipe(FT.recipe())
    ck = torch.load(parent, map_location="cpu", weights_only=False, mmap=True)
    if ck["cfg"] != launch_cfg or ck["world_seed"] != FT.WORLD_SEED:
        raise ValueError("The shadow checkpoint has a different recipe or seed")
    if (ck["state"]["frames"], ck["state"]["update"]) != (SHADOW_FRAMES, SHADOW_END):
        raise ValueError(f"The full continuation needs the completed 500-update checkpoint, got {ck['state']}")
    eye = ck["fixation_controller"]
    if (not eye["initialized"] or eye["rung"] != 0 or eye["served_version"] != 0
            or eye["trace_rows"] != SHADOW_UPDATES * FT.FRAMES_PER_UPDATE):
        raise ValueError("The checkpoint does not record the complete uniform shadow block")
    return ck


def start(ck, cfg, out, qualify=True):
    first = cfg["transfer"]["first_checkpoint"]
    log = out / "log.jsonl"
    if log.exists() and any("update" in json.loads(line) for line in log.read_text().splitlines()):
        raise RuntimeError("Full-transfer progress exists without a recoverable checkpoint")
    eye = dict(ck["fixation_controller"], trace_rows=0, log_bytes=0)
    if qualify:
        device = torch.device("cuda", torch.cuda.current_device())
        with torch.random.fork_rng(devices=[device.index]):
            model = M.M0(cfg).eval().to(device)
            model.load_state_dict(ck["model"])
            controller = JointController(model, cfg, out, device, FT.WORLD_SEED)
            controller.load_state(eye)
            bounds = evaluate(model, controller, D.load_split(cfg)["monitor"])
            if bounds is not None:
                controller.publish(version=controller.version, frames=SHADOW_FRAMES, **bounds)
            eye = controller.state()
            # Persist the GPU state before freeing the evaluation graph below.
            ck["fixation_controller"] = eye
            del controller, model
    state = dict(ck["state"], next_ckpt=first)
    ck.update(cfg=cfg, provenance=TR.run_provenance(cfg), state=state, fixation_controller=eye)
    pending = log.with_suffix(".partial")
    pending.write_text("".join(json.dumps({"checkpoint": k, "monitor": None, "before_full_transfer": True}) + "\n"
                               for k in range(1, first)))
    pending.replace(log)
    TR.atomic_checkpoint(ck, out / "latest.pt")
    CE.EYE.clear()
    print("full continuation staged", state, "rung", eye["rung"], "target update", END, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.parent.parent / "log.jsonl"
    if not any(row.get("update") == SHADOW_END and row.get("checkpoint") == 52 and row.get("monitor") is not None
               for row in map(json.loads, manifest.read_text().splitlines())):
        raise RuntimeError("The 500-update shadow checkpoint and monitor must have completed")
    cfg = recipe(TR.file_sha256(args.parent))
    install(cfg)
    if not (args.out / "latest.pt").exists():
        ck = read_source(args.parent)
        start(ck, cfg, args.out)
        del ck
        torch.cuda.empty_cache()
    TR.p1(cfg, FT.WORLD_SEED, args.out, updates=END, steps=FT.STEPS, evaluate_eye=evaluate)


if __name__ == "__main__":
    main()
