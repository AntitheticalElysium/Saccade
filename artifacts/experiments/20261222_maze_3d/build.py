"""The arm's package from the canonical one: every change of the 3D arm as an exact, asserted replacement (space.py is new).

    python build.py        # writes saccade/ here from the repository's saccade/
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE.parents[2] / "saccade", HERE / "saccade"
files = {n: (SRC / n).read_text() for n in ("__init__.py", "data.py", "fused.py", "gaze_credit.py", "gaze_rollout.py", "model.py",
                                            "predictive_eye.py", "train.py", "m0.yaml")}


def sub(name, old, new, count=1):
    assert files[name].count(old) == count, (name, files[name].count(old), old[:100])
    files[name] = files[name].replace(old, new)


def span(name, start, end, new):
    """Replace from `start` up to (not including) `end`."""
    s = files[name]
    assert s.count(start) == 1, (name, s.count(start), start[:80])
    a = s.index(start)
    files[name] = s[:a] + new + s[s.index(end, a + len(start)):]


exec((HERE / "edits.py").read_text())
DST.mkdir(exist_ok=True)
for n, s in files.items():
    (DST / n).write_text(s)
