"""One CPU comparison, isolated imports for the old and new checkpoints, no work on the active training job."""

from pathlib import Path
import sys
import subprocess
import time
import os

OUT = Path(__file__).resolve().parent
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
for k in [2, 1]:
    for name in ["old", "new"]:
        if (OUT / f"forecast_{name}_{k}.npz").is_file():
            continue
        mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        if mem < 8600000:
            raise RuntimeError("Host busy")
        cmd = [sys.executable, "-u", str(OUT / "cross.py"), name, str(k)]
        print("stage", time.time(), cmd, flush=True)
        subprocess.run(cmd, check=True)
        print("complete", time.time(), name, k, flush=True)
