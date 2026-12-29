"""Run unmodified CPU tests from 959a0712 without touching anyone's temporary directory."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import os, subprocess, time

HERE = Path(__file__).resolve().parent
A = HERE.parent / "20261228_aw16_motor"
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
base = dict(
    os.environ,
    SPEED_WORLD="maze",
    JAX_PLATFORMS="cpu",
    MAMBA_DETERMINISTIC="1",
    OMP_NUM_THREADS="2",
    MALLOC_ARENA_MAX="2",
    PYTHONDONTWRITEBYTECODE="1",
    MUJOCO_GL="egl",
    MUJOCO_EGL_DEVICE_ID="2",
    LP_NUM_THREADS="1",
)
base.pop("AW16_REHEARSE", None)
base.pop("AW16_FAST", None)
groups = [
    "not (living or watching_leaves or nobody_watched or own_games or plays or exam)",
    "living or watching_leaves",
    "nobody_watched or own_games",
    "plays or exam",
]
mode = sys.argv[1]
if mode == "fast":
    base["AW16_FAST"] = "1"
assert mode in ("fast", "plain")
results = {}
for i in list(map(int, sys.argv[2:])) or range(len(groups)):
    with TemporaryDirectory(prefix="checks-", dir=HERE / "run") as folder:
        code = [
            "-q",
            "-c",
            "/dev/null",
            "--rootdir",
            str(A),
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(Path(folder) / "tmp"),
            str(A / "test_aw16.py"),
            "--durations=5",
            "-k",
            groups[i],
        ]
        t = time.time()
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *code],
            cwd=A,
            env=base,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        msg = result.stdout
        (HERE / "run" / f"{mode}_{i}.out").write_text(msg)
        results[i] = {
            "k": groups[i],
            "code": result.returncode,
            "last": msg.splitlines()[-1:] or ["Interrupted"],
            "wall": time.time() - t,
        }
        print(mode, i, results[i], flush=True)
        (HERE / f"suite_{mode}.json").write_text(json.dumps(results, indent=1) + "\n")
assert all(r["code"] == 0 and "passed" in r["last"][0] for r in results.values())
