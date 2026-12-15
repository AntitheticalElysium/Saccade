"""End-to-end smoke of the canonical AP1 trainer (python -m saccade.train p1) from initialisation, on a schedule
shrunk to minutes. Every mechanism is the canonical one; only these numbers change (SMOKE):
  - 98,304 frames: 48 updates at 16 x 64, then 12 at 16 x 256; checkpoints (releases) every quarter;
  - the eye teaches from the first update, one packet per update, bootstrap at 64 sites (all 49 windows, 50 steps);
  - the release guards are forced open (margins 1e9) and the test takes one reciprocal pair, so the 80% path and its refreshes
    run on an untrained world: the real test runs and is logged, its verdict and power are qualify_check.py's question;
  - the monitor reads 200 windows.
Modes: full (one process), split (stops at update 30, after the first release, then resumes in a new process: run it
twice), compare (the split run must end identical to the full run). Writes run/smoke_{full,split}/ and
run/smoke_compare.json.
Run: MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     .venv/bin/python -m artifacts.experiments.20261210_ap1_canonical.smoke {full|split|compare}
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import predictive_eye as PE, train as TR

HERE = Path(__file__).resolve().parent
SEED, STOP = 1, 30
TAG = "spatial_smoke_"                                                   # 12-15, spatial RoPE; smoke_* is the 12-10 recipe
TIMING = ("sec_per_update", "peak_gib", "eye_release_seconds")


def recipe():
    cfg = TR.load_cfg()
    cfg["p1"].update(frames=98304, checkpoint_every_fraction=0.25)
    cfg["p1"]["monitor"]["windows"] = 200
    eye = cfg["fixation"]["predictive_eye"]
    eye.update(label_after_frames=0, label_interval=1024, bootstrap_sites=64, bootstrap_steps=50, replay_sites=128)
    eye["release"].update(outcome_margin=1e9, visual_margin=1e9, draws=2)
    return cfg


def rows(path):
    """The last record per update (a resumed run re-logs the updates after its checkpoint), timing fields dropped."""
    out = {}
    for r in map(json.loads, path.read_text().splitlines()):
        key = (r.get("update"), "monitor" in r, "eye_release_seconds" in r)
        out[key] = {k: v for k, v in r.items() if k not in TIMING and k != "backfilled"}
    return out


def compare():
    full, split = HERE / f"run/{TAG}full", HERE / f"run/{TAG}split"
    a, b = (torch.load(d / "latest.pt", map_location="cpu", weights_only=False) for d in (full, split))
    report = {"state": a["state"], "split_state": b["state"]}
    report["model_equal"] = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    report["optimizer_equal"] = all(torch.equal(x, y) for s, t in zip(a["opt"]["state"].values(), b["opt"]["state"].values())
                                    for x, y in zip(s.values(), t.values()))
    ea, eb = a["fixation_controller"], b["fixation_controller"]
    report["eye_equal"] = all(torch.equal(ea[w][k], eb[w][k]) for w in ("candidate", "published") for k in ea[w]) and \
        all(ea[k] == eb[k] for k in ("version", "served_version", "labelled", "updates", "trace_rows", "log_bytes"))
    report["eye"] = {k: ea[k] for k in ("version", "served_version", "labelled", "updates", "trace_rows", "initialized")}
    report["bootstrap_alternatives"] = int(ea["anchor"][0].shape[1])
    report["gaze_trace_equal"] = (full / "predictive_gaze.bin").read_bytes() == (split / "predictive_gaze.bin").read_bytes()
    report["gaze_log_equal"] = (full / "predictive_gaze.jsonl").read_text() == (split / "predictive_gaze.jsonl").read_text()
    ra, rb = rows(full / "log.jsonl"), rows(split / "log.jsonl")
    report["log_equal"] = ra == rb
    log = [json.loads(x) for x in (full / "predictive_gaze.jsonl").read_text().splitlines()]
    chunks, releases = [r for r in log if "chunk_frames" in r], [r for r in log if "release_frames" in r]
    first = next(i for i, r in enumerate(chunks) if r["learned_fraction"] > 0)
    report["labels_in_shadow"] = [chunks[i]["labels"] for i in (0, 3, 4, first - 1)]
    report["learned_fraction"] = sorted({r["learned_fraction"] for r in chunks})
    report["releases"] = [{k: r[k] for k in ("release_frames", "version", "served_version", "passed")} for r in releases]
    report["release_readings"] = [r["readings"] for r in releases]
    trace = np.fromfile(full / "predictive_gaze.bin", dtype=PE.TRACE)
    shadow, served = trace[:sum(r["chunk_frames"] for r in chunks[:first])], trace[sum(r["chunk_frames"] for r in chunks[:first]):]
    report["window_share_max"] = {"shadow": float(np.bincount(shadow["window"], minlength=49).max() / len(shadow)),
                                  "served": float(np.bincount(served["window"], minlength=49).max() / len(served))}
    report["speed"] = {s: [r["sec_per_update"] for r in map(json.loads, (full / "log.jsonl").read_text().splitlines())
                           if r.get("steps") == s] for s in (64, 256)}
    report["release_seconds"] = [r["eye_release_seconds"] for r in map(json.loads, (full / "log.jsonl").read_text().splitlines())
                                 if "eye_release_seconds" in r]
    (HERE / f"run/{TAG}compare.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "release_readings"}, indent=1))


def main(mode):
    if mode == "compare":
        return compare()
    out = HERE / "run" / f"{TAG}{mode}"
    stop = STOP if mode == "split" and not (out / "latest.pt").exists() else None
    TR.p1(recipe(), SEED, out, updates=stop, log_every=1)


if __name__ == "__main__":
    main(sys.argv[1])
