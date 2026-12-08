"""Approve-gated V4 continuation with the joint eye and one-way look token."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
from time import perf_counter

import torch

from saccade import gaze_credit as GC, model as M, predictive_eye as PE, train as TR
from .look import LookHead

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
Q = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.eye_qualification")
GRADER = importlib.import_module("artifacts.experiments.20261207_eye_terminal_audit.grader_v2")
JOINT = importlib.import_module("artifacts.experiments.20261207_eye_outcome_credit.teacher")
HERE = Path(__file__).resolve().parent
START, START_FRAMES = FT.SOURCE_UPDATE, FT.SOURCE_FRAMES
STRIDE, REVIEW = 500, 1500
BASE, WINDOW = PE.Controller, PE.Head
SOURCES = tuple(dict.fromkeys((*FT.SOURCES, *(str(Path(x).resolve().relative_to(TR.ROOT)) for x in (
    __file__, HERE / "look.py", Q.__file__, JOINT.__file__, GRADER.__file__, GRADER.terminal.__file__)))))


class Controller(FT.ShadowController):
    def prepare(self, *args, **kwargs):
        if not self.initialized or self.rung:
            return BASE.prepare(self, *args, **kwargs)
        return super().prepare(*args, **kwargs)

    def publish(self, *, version, frames, **bounds):
        return Q.publish(self, version, frames, **bounds)


def recipe(budget, eye):
    cfg = FT.recipe(updates=budget, checkpoint_updates=STRIDE)
    cfg["p1"]["out_dir"] = str(HERE.relative_to(TR.ROOT) / "run" / eye)
    cfg["transfer"].pop("shadow_sha256")
    cfg["transfer"].update(acquisition="joint_guarded", eye=eye, sampler="reward_and_continuation",
                           grader_revision=GRADER.IDENTITY, review_at=REVIEW, outcome_margin=Q.OUTCOME_MARGIN,
                           visual_margin=Q.VISUAL_MARGIN)
    cfg["fixation"]["predictive_eye"].update(head=eye, release_after_frames=START_FRAMES + STRIDE * FT.FRAMES_PER_UPDATE)
    return cfg


def install(cfg):
    FT.CE.install(SOURCES, cfg["record"]["denoiser_noise"])
    PE.Controller = Controller
    PE.Head = LookHead if cfg["transfer"]["eye"] == "look" else WINDOW
    PE.select_sites = JOINT.sites  # The canonical Credit already includes continuation.
    TR.lr_factor = lambda frames, recipe: FT.LR_FACTOR


def stage(cfg, out):
    """Keep the parent's world weights, Adam, RNG, stream, belief and record state."""
    if TR.file_sha256(FT.SOURCE) != FT.SOURCE_SHA:
        raise ValueError("The V4 source differs from the reviewed checkpoint")
    source = torch.load(FT.SOURCE, map_location="cpu", weights_only=False, mmap=True)
    if (source["state"]["update"], source["state"]["frames"]) != (START, START_FRAMES):
        raise ValueError("Expected V4 ckpt_10 at global update 7,813")
    if source["cfg"] != FT.V4.recipe() or source["fixation_controller"] is not None:
        raise ValueError("The parent must be the V4 world before the previous eye transfer")
    log = out / "log.jsonl"
    first = cfg["transfer"]["first_checkpoint"]
    placeholders = "".join(json.dumps({"checkpoint": k, "monitor": None, "before_joint_transfer": True}) + "\n"
                           for k in range(1, first))
    if ((log.exists() and log.read_text()!=placeholders) or (out / "predictive_gaze.bin").exists()
            or (out / "predictive_gaze.jsonl").exists()):
        raise RuntimeError("Run history exists without a durable latest.pt")
    with torch.random.fork_rng(devices=[]):
        model = M.M0(cfg)
        controller = Controller(model, cfg, out, torch.device("cpu"), FT.WORLD_SEED)
        eye = controller.state()
    state = dict(source["state"], next_ckpt=first)
    source.update(state=state, fixation_controller=eye, cfg=cfg, provenance=TR.run_provenance(cfg))
    # Keep the trainer from looking for historical checkpoint files in the new run directory.
    pending = out / "log.partial"
    pending.write_text(placeholders)
    pending.replace(log)
    TR.atomic_checkpoint(source, out / "latest.pt")
    FT.CE.EYE.clear()


def evaluate(model, controller, episodes):
    t0 = perf_counter()
    try:
        bounds = GRADER.evaluate(model, controller, episodes)
    except (RuntimeError, ValueError) as error:
        # Fail closed. A qualification failure supplies no release evidence.
        failed = {"version": controller.version, "seconds": perf_counter() - t0, "error": str(error)}
        with (controller.trace.parent / "eye_qualification_failures.jsonl").open("a") as f:
            f.write(json.dumps(failed) + "\n")
        print("eye qualification deferred", failed, flush=True)
        return None
    # The reused common-history evaluator names its first column reward. The acquired-history
    # guards below that column still score reward and termination independently.
    bounds["common"]["column_0"] = GC.CREDIT_TARGETS[0]
    return bounds


def verify_latest(out, cfg, relative):
    saved = torch.load(out / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
    absolute = START + relative
    expected = START_FRAMES + relative * FT.FRAMES_PER_UPDATE
    if saved["cfg"] != cfg or (saved["state"]["update"], saved["state"]["frames"]) != (absolute, expected):
        raise RuntimeError("The expected checkpoint did not land on its durable boundary")
    monitor = next((r for r in map(json.loads,(out/"log.jsonl").read_text().splitlines())
                    if r.get("update")==absolute and r.get("monitor") is not None),None)
    if monitor is None or not (out/f"ckpt_{monitor['checkpoint']:02d}.pt").is_file():
        raise RuntimeError("The numbered checkpoint and its monitor must both be present")
    eye = saved["fixation_controller"]
    if eye["credit_targets"] != GC.CREDIT_TARGETS or not eye["initialized"] or not eye["optimizer"]["state"]:
        raise RuntimeError("Missing fitted joint eye or its optimizer")
    names = ("opt", "carry", "cache", "record", "streams", "rng")
    if any(saved[k] is None for k in names):
        raise RuntimeError("Missing native training state")
    trace = out / "predictive_gaze.bin"
    log = out / "predictive_gaze.jsonl"
    if (eye["trace_rows"] != expected-START_FRAMES or trace.stat().st_size != eye["trace_rows"]*PE.TRACE.itemsize
            or log.stat().st_size != eye["log_bytes"]):
        raise RuntimeError("The eye history and checkpoint do not agree")
    exposure=Counter()
    for row in map(json.loads,log.read_text().splitlines()):
        exposure[str(row["learned_fraction"])]+=row["chunk_frames"]
    if sum(exposure.values())!=eye["trace_rows"]:
        raise RuntimeError("The fixation exposure log does not account for all trained frames")
    return {"update": absolute, "frames": expected, "checkpoint": monitor["checkpoint"],
            "latest_sha256": TR.file_sha256(out/"latest.pt"), "eye_version": eye["version"],
            "served_version": eye["served_version"], "eye_rung": eye["rung"],
            "credit_targets": eye["credit_targets"], "trace_rows": eye["trace_rows"],
            "frames_by_learned_mixture": dict(exposure)}


def run(args):
    cfg = recipe(args.budget, args.eye)
    out = args.out if args.out else HERE / "run" / args.eye
    if args.describe:
        print(json.dumps({"source":str(FT.SOURCE),"source_update":START,"review_update":START+REVIEW,
                          "requested_stop":START+args.through,"planned_end":START+args.budget,"out":str(out),
                          "recipe":cfg["transfer"]}, indent=2))
        return
    if not args.through:
        raise ValueError("Choose --through 1500 or the planned final update count")
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if args.through != REVIEW:
        checkpoint = next((r for r in map(json.loads,(out / "log.jsonl").read_text().splitlines())
                           if r.get("update") == START+REVIEW and r.get("monitor") is not None),None) if latest.exists() else None
        if checkpoint is None:
            raise ValueError("The 1,500-update checkpoint and monitor must finish before continuing")
    if latest.exists():
        prior = torch.load(latest, map_location="cpu", weights_only=False, mmap=True)
        if prior["cfg"] != cfg or prior["state"]["update"] > START + args.through:
            raise ValueError("Resume requires the original eye recipe and full schedule")
        del prior
    install(cfg)
    if not latest.exists():
        stage(cfg, out)
    TR.p1(cfg, FT.WORLD_SEED, out, updates=START+args.through, steps=FT.STEPS, evaluate_eye=evaluate)
    receipt=verify_latest(out,cfg,args.through)
    pending=out/f"through_{args.through}.partial"
    pending.write_text(json.dumps(receipt,indent=2)+"\n")
    pending.replace(out/f"through_{args.through}.json")
    print(json.dumps(receipt), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye",choices=("look","window"),default="look")
    parser.add_argument("--budget",type=int,choices=(5000,6000),default=5000)
    parser.add_argument("--through",type=int)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--describe",action="store_true")
    args=parser.parse_args()
    if args.through not in ((None,REVIEW,args.budget) if args.describe else (REVIEW,args.budget)):
        parser.error("--through must be 1500 or the planned final budget")
    if args.describe and args.through is None:
        args.through=REVIEW
    run(args)


if __name__=="__main__":
    main()
