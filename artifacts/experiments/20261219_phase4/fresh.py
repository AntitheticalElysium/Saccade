"""Fresh camera histories using the existing collector and v3521. No changes to prior modules on disk."""

from pathlib import Path
import os, sys, subprocess, time, json, builtins
from importlib import import_module
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
BASE = P / "20261218_phase2"
CACHE = Path.home() / ".cache" / "saccade_runs/20261218_request_context/data"
GROUPS = range(13, 17)
N = 1200


def series(*args):
    return GROUPS if args == (9,) else builtins.range(*args)


def gpu_check():
    # Never start a new pass alongside an external compute job. Let short jobs clear.
    for _ in range(20):
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
        ).decode()
        busy = [
            r
            for r in out.splitlines()
            if r
            and not r.startswith(str(os.getpid()) + ",")
            and r.split(",")[-1].strip().isdigit()
            and int(r.split(",")[-1]) >= 360
        ]
        if not busy:
            return
        print("Pausing for other GPU process", busy, flush=True)
        time.sleep(15)
    raise RuntimeError("GPU occupied, safe to resume later")


def collect():
    mod = import_module("artifacts.experiments.20261218_phase2.collect")
    mod.RUN = RUN
    mod.T = N
    mod.range = series
    mod.main(False)
    hashes = []
    counts = []
    for g in range(17):
        path = RUN if g >= 13 else CACHE
        d = json.loads((path / f"batch{g}.json").read_text())
        hashes += d["hashes"]
        if g >= 13:
            counts.append({k: d[k] for k in ["g", "steps", "ends", "offsets", "hashes"]})
    assert len(set(hashes)) == len(hashes) == 408
    (ROOT / "acquisition.json").write_text(json.dumps(counts, indent=1) + "\n")


def encode():
    gpu_check()
    mod = import_module("artifacts.experiments.20261218_phase2.encode")
    mod.RUN = RUN
    mod.range = series
    mod.addresses = lambda m: None
    check = mod.guard
    calls = [0]

    def safe():
        check()
        if calls[0] % 16 == 0:
            gpu_check()
        calls[0] += 1

    mod.guard = safe
    mod.main()


if __name__ == "__main__":
    globals()[sys.argv[1]]()
