"""Recheck the staged CPU-only motor tests, including the updated noise/goal branches."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
APP = HERE.parent / "20261228_aw16_motor"
ENV = dict(
    os.environ,
    SPEED_WORLD="maze",
    MAMBA_DETERMINISTIC="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    JAX_PLATFORMS="cpu",
    PYTHONDONTWRITEBYTECODE="1",
    PYOPENGL_PLATFORM="egl",
    MUJOCO_GL="egl",
    MUJOCO_EGL_DEVICE_ID="0",
    __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    MESA_LOADER_DRIVER_OVERRIDE="llvmpipe",
    GALLIUM_DRIVER="llvmpipe",
    LIBGL_ALWAYS_SOFTWARE="1",
    LP_NUM_THREADS="1",
)
assert ENV["CUDA_VISIBLE_DEVICES"] == ""
for v in ("AW16_FAST", "AW16_REHEARSE"):
    ENV.pop(v, None)


def identity():
    files = sorted(APP.glob("*.py"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run():
    baseline = identity()
    sub = ["living or watching_leaves", "nobody_watched or own_games", "plays or exam or instruction_alone"]
    parts = [("fast", "not (" + " or ".join(sub) + ")", 9)]
    parts.extend(("fast", clause, count) for clause, count in zip(sub, [2, 2, 3]))
    # The last two groups include tests modified or added after the initial suite.
    parts.extend([("plain", "own_games", 1), ("plain", sub[-1], 3)])
    scratch = HERE / "run"
    scratch.mkdir(exist_ok=True)
    rows = []
    assert len(re.findall(r"^def test_", (APP / "test_aw16.py").read_text(), re.M)) == 16
    for i, (mode, pattern, count) in enumerate(parts):
        env = dict(ENV)
        if mode == "fast":
            env["AW16_FAST"] = "1"
        assert baseline == identity()
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="current-", dir=scratch) as temp:
            p = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-c", "/dev/null", "--rootdir", str(APP),
                "-p", "no:cacheprovider", "--basetemp", str(Path(temp) / "files"),
                "test_aw16.py", "-k", pattern],
                cwd=APP, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1100,
            )
            (scratch / f"current-{i}.out").write_text(p.stdout)
            end = p.stdout.splitlines()[-1:] or ["Incomplete"]
            ok = bool(re.search(rf"\b{count} passed\b", end[0])) and p.returncode == 0
            assert identity() == baseline
            row = dict(mode=mode, selection=pattern, expected=count, checked=ok, summary=end[0],
                       wall=round(time.monotonic()-start, 2))
            rows.append(row)
            print(row, flush=True)
            (HERE / "current_suite.json").write_text(json.dumps(dict(digests=baseline, tests=rows), indent=1)+"\n")
    assert all(r["checked"] for r in rows)


if __name__ == "__main__":
    run()
