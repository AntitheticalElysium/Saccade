"""Resume the durable 1,500 checkpoint with the explicitly approved exposure schedule."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from saccade import predictive_eye as PE, train as TR
from . import train as arm


def schedule(passed_at_1000):
    start = 2000 if passed_at_1000 else 2500
    return [[1500, 1], [start, 2], [start + 1000, 3], [start + 2000, 4]]


def desired_rung(stages, relative_update, initial_rung):
    return max([initial_rung, *(rung for at, rung in stages if relative_update >= at)])


def append_row(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


class ScheduledController(arm.Controller):
    def scheduled_rung(self, frames):
        policy = self.cfg["transfer"]["exposure_policy"]
        relative = (frames - arm.START_FRAMES) // arm.FT.FRAMES_PER_UPDATE
        return relative, desired_rung(policy["stages"], relative, policy["initial_rung"])

    @torch.no_grad()
    def apply_schedule(self, frames, guard_passed=None):
        relative, target = self.scheduled_rung(frames)
        if self.rung >= target:
            return
        if not self.initialized:
            raise RuntimeError("The scheduled policy requires a fitted look head")
        old = self.rung
        self.published.load_state_dict(self.candidate.state_dict())
        self.served_version = self.version
        self.rung = target
        self.mixture.fill_(PE.RAMP[target])
        append_row(self.trace.parent / "eye_schedule.jsonl", dict(relative_update=relative, frames=frames,
                   old_rung=old, rung=self.rung, fraction=PE.RAMP[self.rung], version=self.served_version,
                   guard_passed=guard_passed, reason="scheduled_exposure"))

    def prepare(self, chunk, streams, carry, belief, record, frames, update):
        # Still enforce the transition if the preceding checkpoint's grader was interrupted.
        self.apply_schedule(frames)
        return super().prepare(chunk, streams, carry, belief, record, frames, update)

    @torch.no_grad()
    def publish(self, *, version, frames, common, outcomes, fraction):
        if (version != self.version or not self.initialized or frames < self.settings["release_after_frames"]
                or frames <= self.last_validation_frame):
            return False
        _, target = self.scheduled_rung(frames)
        previous = self.rung
        if target > previous:
            accepted = super().publish(version=version, frames=frames, common=common, outcomes=outcomes, fraction=fraction)
            self.apply_schedule(frames, accepted)
            if accepted:
                append_row(self.trace.parent / "eye_schedule.jsonl", dict(
                    relative_update=(frames-arm.START_FRAMES)//arm.FT.FRAMES_PER_UPDATE, frames=frames,
                    old_rung=previous, rung=self.rung, fraction=PE.RAMP[self.rung], version=self.served_version,
                    guard_passed=True, reason="qualified_at_scheduled_boundary"))
            return self.rung > previous

        # Use the original guard for the evidence, then retain the serving policy for this block.
        published = deepcopy(self.published.state_dict())
        served = self.served_version
        accepted = super().publish(version=version, frames=frames, common=common, outcomes=outcomes, fraction=fraction)
        if accepted:
            self.published.load_state_dict(published)
            self.served_version = served
            self.rung = previous
            self.mixture.fill_(PE.RAMP[previous])
        append_row(self.trace.parent / "eye_schedule.jsonl", dict(
            relative_update=(frames-arm.START_FRAMES)//arm.FT.FRAMES_PER_UPDATE, frames=frames,
            old_rung=previous, rung=self.rung, fraction=PE.RAMP[self.rung], version=self.served_version,
            guard_passed=accepted, reason="observed_guard_between_boundaries"))
        return False


def initial_policy(source_dir, eye):
    report = source_dir / "eye_qualification.jsonl"
    qualified = [json.loads(x) for x in report.read_text().splitlines()] if report.is_file() else []
    by_1000 = any(r["accepted"] and r["fraction_tested"] >= .2
                  and r["frames"] <= arm.START_FRAMES + 1000 * arm.FT.FRAMES_PER_UPDATE for r in qualified)
    return dict(mode="approved_schedule", passed_by_1000=by_1000,
                initial_rung=eye["rung"], stages=schedule(by_1000))


def verified_review_receipt(source_dir, recipe):
    receipt = arm.verify_latest(source_dir, recipe, arm.REVIEW)
    saved = json.loads((source_dir / "through_1500.json").read_text())
    # The verifier uses a tuple for the credit targets, while the receipt stores a JSON array.
    if saved != json.loads(json.dumps(receipt)):
        raise RuntimeError("The durable review checkpoint does not match its receipt")
    return saved


def stage(source, source_dir, cfg, out, receipt, provenance):
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=".scheduled-", dir=out.parent) as temp:
        work = Path(temp)
        for name in ("log.jsonl", "predictive_gaze.bin", "predictive_gaze.jsonl", "eye_evaluations.jsonl",
                     "eye_qualification.jsonl", "eye_qualification_failures.jsonl"):
            origin = source_dir / name
            if origin.exists():
                shutil.copyfile(origin, work / name)
        eye = dict(source["fixation_controller"])
        policy = cfg["transfer"]["exposure_policy"]
        initial = desired_rung(policy["stages"], arm.REVIEW, eye["rung"])
        if initial > eye["rung"]:
            eye.update(rung=initial, served_version=eye["version"], published=deepcopy(eye["candidate"]))
        event = dict(relative_update=arm.REVIEW, frames=source["state"]["frames"],
                     old_rung=policy["initial_rung"], rung=eye["rung"], fraction=PE.RAMP[eye["rung"]],
                     version=eye["served_version"], reason="scheduled_handoff" if initial>policy["initial_rung"] else "retained_qualified_eye")
        append_row(work / "eye_schedule.jsonl", event)
        (work / "handoff.json").write_text(json.dumps(dict(source_review=receipt, policy=policy, initial=event), indent=2)+"\n")
        ck = dict(source, cfg=cfg, provenance=provenance, fixation_controller=eye)
        TR.atomic_checkpoint(ck, work / "latest.pt")
        os.replace(work, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        raise ValueError("The review and continuation directories must be separate")
    prior = arm.recipe(5000, "look")
    receipt = verified_review_receipt(args.source, prior)
    ck = torch.load(args.source/"latest.pt", map_location="cpu", weights_only=False, mmap=True)
    arm.install(prior)
    TR.validate_resume(ck, prior, arm.FT.WORLD_SEED, TR.run_provenance(prior))
    cfg = deepcopy(prior)
    cfg["p1"]["out_dir"] = str(args.out)
    cfg["transfer"]["exposure_policy"] = initial_policy(args.source, ck["fixation_controller"])
    cfg["transfer"]["review_sha256"] = receipt["latest_sha256"]
    inherited = TR.run_provenance

    def provenance(recipe):
        result = inherited(recipe)
        src = Path(__file__).resolve()
        result["source_sha256"][str(src.relative_to(TR.ROOT))] = TR.file_sha256(src)
        return result

    TR.run_provenance = provenance
    PE.Controller = ScheduledController
    if not args.out.exists():
        stage(ck, args.source, cfg, args.out, receipt, provenance(cfg))
    del ck
    TR.p1(cfg, arm.FT.WORLD_SEED, args.out, updates=arm.START+5000, steps=arm.FT.STEPS, evaluate_eye=arm.evaluate)
    done = arm.verify_latest(args.out, cfg, 5000)
    tmp = args.out / "through_5000.partial"
    tmp.write_text(json.dumps(done, indent=2)+"\n")
    tmp.replace(args.out / "through_5000.json")
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
