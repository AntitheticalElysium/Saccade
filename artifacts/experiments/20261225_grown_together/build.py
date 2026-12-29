"""The two worlds' packages with one way of asking: every change as an exact, asserted replacement in the package that the finished agent of that world was trained with
(edits.py), beside what is new and the same for both: asking.py and motor.py.

    python build.py        # saccade/ as it was then (THEN) -> arm/craftax/saccade/;   ../20261222_maze_3d/saccade/ -> arm/maze/saccade/
"""
import re, shutil, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
THEN = "b18143be"                                                        # (one way of asking is canonical since 28 December: these edits no longer apply to saccade/)
FILES = ("__init__.py", "data.py", "fused.py", "gaze_credit.py", "gaze_rollout.py", "model.py", "predictive_eye.py", "train.py", "m0.yaml")


def build(world, source):
    files = {n: (source / n).read_text() if source else subprocess.check_output(["git", "show", f"{THEN}:saccade/{n}"], cwd=ROOT, text=True) for n in FILES}

    def sub(name, old, new, count=1):
        assert files[name].count(old) == count, (world, name, files[name].count(old), old[:100])
        files[name] = files[name].replace(old, new)

    def span(name, start, end, new):
        """Replace from `start` up to (not including) `end`."""
        s = files[name]
        assert s.count(start) == 1, (world, name, s.count(start), start[:80])
        a = s.index(start)
        files[name] = s[:a] + new + s[s.index(end, a + len(start)):]
    exec((HERE / "edits.py").read_text(), dict(sub=sub, span=span, files=files, MAZE=world == "maze", re=re))
    out = HERE / "arm" / world / "saccade"
    out.mkdir(parents=True, exist_ok=True)
    for n, s in files.items():
        (out / n).write_text(s)
    for n in ("asking.py", "motor.py", "watch.py"):
        shutil.copy(HERE / n, out / n)
    if world == "maze":
        shutil.copy(source / "space.py", out / "space.py")


if __name__ == "__main__":
    build("craftax", None)
    build("maze", HERE.parent / "20261222_maze_3d/saccade")
    print("built")
