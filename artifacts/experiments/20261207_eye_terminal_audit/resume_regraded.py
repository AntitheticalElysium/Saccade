"""Resume at the durable 1,500-update checkpoint with the revised grader."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import traceback

import torch

from saccade import data as D, model as M, predictive_eye as PE, train as TR

from . import grader_v2 as G

LEGACY, ARM, FT = G.LEGACY, G.ARM, G.LEGACY.FT
HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "20261207_ap1p4_finetune/run"
OLD_RUN, NEW_RUN = RUN / "full", RUN / "regraded"
SWITCH, CHECKPOINT = 1500, 28
SOURCES = (*LEGACY.SOURCES, *(str(p.relative_to(TR.ROOT)) for p in
                              (Path(__file__), Path(G.__file__), Path(G.terminal.__file__))))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def checked_source(at, old_run):
    number = 25 + at // 500
    if at not in (1000, SWITCH):
        raise ValueError("A 1,000-update dry run or the intended 1,500-update handoff is required")
    candidate = old_run / f"ckpt_{number:02d}.pt"
    ck = load(candidate)
    parent = old_run.parent / "world/ckpt_52.pt"
    old_cfg = LEGACY.recipe(TR.file_sha256(parent))
    old_provenance = ARM.ORIGINAL["run_provenance"](old_cfg)
    old_provenance["source_sha256"].update({p: TR.file_sha256(TR.ROOT / p) for p in LEGACY.SOURCES})
    TR.validate_resume(ck, old_cfg, FT.WORLD_SEED, old_provenance)
    frames = FT.SOURCE_FRAMES + at * FT.FRAMES_PER_UPDATE
    update = FT.SOURCE_UPDATE + at
    if ck["state"] != dict(frames=frames, update=update, next_ckpt=number + 1):
        raise ValueError(f"Unexpected boundary state: {ck['state']}")
    prev = parent if at == 1000 else old_run / f"ckpt_{number-1:02d}.pt"
    prev_ck = load(prev)
    if prev_ck["state"]["update"] != update - 500:
        raise ValueError("The immediately preceding publication checkpoint is missing")
    prior = prev_ck["fixation_controller"]
    eye = ck["fixation_controller"]
    # The old grader ran just before this save. Reassess the same candidate from the policy that
    # actually collected these 500 updates, so there is exactly one promotion opportunity.
    old_eye = {k: eye[k] for k in ("rung", "served_version", "last_validation_frame")}
    old_rung, old_version = eye["rung"], eye["served_version"]
    if old_rung not in (prior["rung"], prior["rung"] + 1):
        raise ValueError("Unexpected publication history")
    if eye["trace_rows"] != (at - 500) * FT.FRAMES_PER_UPDATE or not eye["initialized"]:
        raise ValueError("Incomplete eye trace at the handoff")
    if any(k not in ck for k in ("model", "opt", "streams", "rng", "carry", "cache", "record")):
        raise ValueError("Incomplete trainer state at the handoff")
    receipt = dict(source_sha256=TR.file_sha256(candidate), previous_sha256=TR.file_sha256(prev),
                   state=ck["state"], old_grader_source=ck["provenance"]["source_sha256"],
                   old_eye=old_eye, old_version=old_version, retained_rung=prior["rung"],
                   retained_served_version=prior["served_version"])
    return ck, prior, receipt, candidate


def recipe(old, out):
    cfg = deepcopy(old)
    cfg["transfer"]["grader_revision"] = G.IDENTITY
    cfg["p1"]["out_dir"] = str(out)
    return cfg


def copy_prefix(src, dst, count):
    if src.stat().st_size < count:
        raise ValueError(f"Truncated source run log: {src}")
    partial = dst.with_suffix(dst.suffix + ".partial")
    with src.open("rb") as f, partial.open("wb") as g:
        rem = count
        while rem:
            data = f.read(min(rem, 1 << 20))
            if not data:
                raise ValueError(f"Incomplete source prefix: {src}")
            g.write(data)
            rem -= len(data)
    partial.replace(dst)


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def stage(ck, prior, receipt, source, out):
    """Publish a restartable checkpoint before starting requalification."""
    latest = out / "latest.pt"
    if latest.exists():
        raise FileExistsError(latest)
    out.mkdir(parents=True, exist_ok=True)
    old_run = source.parent
    cfg = recipe(ck["cfg"], out)
    eye = dict(ck["fixation_controller"], published=prior["published"], rung=prior["rung"],
               served_version=prior["served_version"], last_validation_frame=prior["last_validation_frame"])
    copy_prefix(old_run / "predictive_gaze.bin", out / "predictive_gaze.bin", eye["trace_rows"] * PE.TRACE.itemsize)
    copy_prefix(old_run / "predictive_gaze.jsonl", out / "predictive_gaze.jsonl", eye["log_bytes"])
    log = out / "log.jsonl"
    partial = log.with_suffix(".partial")
    update, number = ck["state"]["update"], ck["state"]["next_ckpt"] - 1
    with (old_run / log.name).open() as src, partial.open("w") as dst:
        for line in src:
            row = json.loads(line)
            if row.get("update", update) <= update and row.get("checkpoint", number) <= number:
                dst.write(line)
    partial.replace(log)
    link = out / source.name
    if not link.exists():
        os.link(source, link)
    ck.update(cfg=cfg, provenance=TR.run_provenance(cfg), fixation_controller=eye,
              grader_migration={"receipt": receipt, "qualified": False})
    TR.atomic_checkpoint(ck, latest)
    write_json(out / "migration.json", dict(receipt, new_grader=G.IDENTITY, new_sources=ck["provenance"]["source_sha256"]))
    print("migration staged", ck["state"], "candidate", eye["version"], "rung", eye["rung"], flush=True)
    return cfg


def evaluate(model, controller, episodes):
    try:
        return G.evaluate(model, controller, episodes)
    except Exception as error:
        traceback.print_exc()
        failure = dict(candidate=controller.version, grader=G.IDENTITY, error=f"{type(error).__name__}: {error}")
        with (controller.trace.parent / "eye_qualification_failures.jsonl").open("a") as f:
            f.write(json.dumps(failure) + "\n")
        print("revised qualification deferred", failure, flush=True)
    torch.cuda.empty_cache()
    return None


def qualify_staged(ck, cfg, out):
    marker = ck["grader_migration"]
    if marker["qualified"]:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device.index]):
        model = M.M0(cfg).eval().to(device)
        model.load_state_dict(ck["model"])
        controller = LEGACY.JointController(model, cfg, out, device, FT.WORLD_SEED)
        controller.load_state(ck["fixation_controller"])
        bounds = evaluate(model, controller, D.load_split(cfg)["monitor"])
        accepted = False
        if bounds is not None:
            accepted = controller.publish(version=controller.version, frames=ck["state"]["frames"], **bounds)
        ck["fixation_controller"] = controller.state()
        marker.update(qualified=True, evaluation_completed=bounds is not None, accepted=accepted)
        TR.atomic_checkpoint(ck, out / "latest.pt")
        print("regrade decision", dict(update=ck["state"]["update"], version=controller.version,
                                      rung=controller.rung, accepted=accepted, evaluated=bounds is not None), flush=True)
        del controller, model
    ARM.EYE.clear()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", type=Path, default=OLD_RUN)
    parser.add_argument("--out", type=Path, default=NEW_RUN)
    parser.add_argument("--validate-at", type=int)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == args.old_run.resolve():
        raise ValueError("The regraded stage must use a separate run directory")
    if args.validate_at is not None and not args.stage_only:
        ck, _, receipt, _ = checked_source(args.validate_at, args.old_run)
        print(json.dumps(dict(state=ck["state"], source=receipt["source_sha256"], verified=True)))
        return
    latest = out / "latest.pt"
    if not latest.exists():
        ck, prior, receipt, source = checked_source(args.validate_at or SWITCH, args.old_run)
        cfg = recipe(ck["cfg"], out)
        ARM.install(SOURCES, cfg["record"]["denoiser_noise"])
        PE.Controller = LEGACY.JointController
        TR.lr_factor = lambda frames, config: FT.LR_FACTOR
        stage(ck, prior, receipt, source, out)
    else:
        ck = load(latest)
        cfg = ck["cfg"]
        if cfg["transfer"].get("grader_revision") != G.IDENTITY or cfg["p1"]["out_dir"] != str(out):
            raise ValueError("The output checkpoint belongs to a different grader or directory")
        ARM.install(SOURCES, cfg["record"]["denoiser_noise"])
        PE.Controller = LEGACY.JointController
        TR.lr_factor = lambda frames, config: FT.LR_FACTOR
        TR.validate_resume(ck, cfg, FT.WORLD_SEED, TR.run_provenance(cfg))
    if args.stage_only:
        return
    if ck["state"]["update"] < FT.SOURCE_UPDATE + SWITCH:
        raise ValueError("The 1,500-update migration is needed before launching training")
    if "grader_migration" in ck:
        qualify_staged(ck, cfg, out)
    del ck
    TR.p1(cfg, FT.WORLD_SEED, out, updates=LEGACY.END, steps=FT.STEPS, evaluate_eye=evaluate)


if __name__ == "__main__":
    main()
