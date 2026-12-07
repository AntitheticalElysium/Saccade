"""Run a short checkpoint/resume smoke of the shadow-only steering continuation."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch

from saccade import predictive_eye as PE

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")


def checkpoint(out, relative):
    state = torch.load(out / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
    assert state["state"]["frames"] == FT.SOURCE_FRAMES + relative * FT.FRAMES_PER_UPDATE
    assert state["state"]["update"] == FT.SOURCE_UPDATE + relative
    eye = state["fixation_controller"]
    assert eye["initialized"] and eye["rung"] == eye["served_version"] == 0
    assert eye["trace_rows"] == relative * FT.FRAMES_PER_UPDATE
    trace = np.fromfile(out / "predictive_gaze.bin", dtype=PE.TRACE)
    assert len(trace) == eye["trace_rows"] and np.allclose(trace["probability"], 1 / 49)
    assert set(state["record"]) == {"raw", "capped"}
    return eye["labelled"], eye["version"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("start", "cycle"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "cycle" and args.updates < 4:
        ap.error("The cycle needs a checkpoint at update two and at least two more updates")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Supply a fresh smoke output directory")
    cfg = FT.check_recipe(FT.recipe(args.updates, 2))
    cfg["p1"]["monitor"]["windows"] = 6
    FT.install(cfg)
    FT.run(cfg, args.out, stop_after=2, evaluate=False)
    labels, version = checkpoint(args.out, 2)
    assert labels > 608 and version > 1
    print("first checkpoint", labels, version, flush=True)
    if args.mode == "cycle":
        torch.cuda.empty_cache()
        FT.run(cfg, args.out, evaluate=False)
        labels, version = checkpoint(args.out, args.updates)
        print("resumed checkpoint", labels, version, flush=True)
    print(args.mode, "passed", flush=True)


if __name__ == "__main__":
    main()
