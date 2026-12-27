"""Rebuild the ignored maze package from tracked sources in a new scratch tree.
This test never mutates the staging, canonical, or previous trial directories.
"""

import sys, subprocess, hashlib, json, tempfile, shutil, runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIRST = "20261222_maze_3d"
SECOND = "20261225_grown_together"
FINAL = "20261227_ap16_mazes"
BASE = "88236153"
FILES = (
    "__init__.py",
    "data.py",
    "fused.py",
    "gaze_credit.py",
    "gaze_rollout.py",
    "model.py",
    "predictive_eye.py",
    "train.py",
    "m0.yaml",
)


def build(scratch):
    root = scratch / "artifacts/experiments"

    def copy(name, files):
        for f in files:
            path = root / name / f
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(HERE.parent / name / f, path)

    s = scratch / "saccade"
    s.mkdir()
    for src in FILES:
        source = subprocess.check_output(["git", "show", BASE + ":saccade/" + src], cwd=ROOT)
        (s / src).write_bytes(source)
    copy(FIRST, ["build.py", "edits.py", "saccade/space.py"])
    copy(SECOND, ["build.py", "edits.py", "asking.py", "motor.py", "watch.py"])
    copy("20261226_query_speed", ["base.sha256"])
    copy(FINAL, ["build.py"])
    runpy.run_path(str(root / FIRST / "build.py"))
    runpy.run_path(str(root / SECOND / "build.py"))["build"]("maze", root / FIRST / "saccade")
    runpy.run_path(str(root / FINAL / "build.py"))["make"]()
    output = root / FINAL / "arm/maze/saccade"
    expected = json.loads((HERE.parent / FINAL / "package.json").read_text())
    assert expected == json.loads((root / FINAL / "package.json").read_text())
    assert all(hashlib.sha256((output / f).read_bytes()).hexdigest() == v for f, v in expected.items())
    print(len(expected), "files match", BASE)
    return output


if __name__ == "__main__":
    if len(sys.argv) > 1:
        where = Path(sys.argv[1]).resolve()
        where.mkdir(parents=True, exist_ok=False)
        print(build(where))
    else:
        with tempfile.TemporaryDirectory() as d:
            build(Path(d))
