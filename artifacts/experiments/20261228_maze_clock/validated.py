"""Reversible clock options for the exact-geometry staging package with ordered derivatives.
This file contains a smoke test only. It has no production launch or go flag.
"""

from contextlib import contextmanager
from pathlib import Path
import sys
import hashlib
from unittest.mock import patch
import installation as original
from runtime import B, TR, variants, HERE

CAMERA = HERE.parent / "20261228_camera_world"
sys.path.insert(0, str(CAMERA))
import stable
import ordered

assert Path(stable.__file__).resolve() == CAMERA / "stable.py"
assert Path(ordered.__file__).resolve() == CAMERA / "ordered.py"

SCORE = original.SCORE


def mark(cfg):
    cfg = original.mark(cfg)
    cfg["implementation"]["derivative"] = "ordered-terminal-v1"
    return cfg


def pin():
    original.pin()
    previous = TR.run_provenance

    def more(cfg):
        seen = previous(cfg)
        for f in [Path(__file__), Path(stable.__file__), Path(ordered.__file__), Path(ordered.ops.__file__)]:
            seen["source_sha256"][str(f.relative_to(B.ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
        return seen

    TR.run_provenance = more


@contextmanager
def chosen(opt=SCORE):
    with stable.use(), original.chosen(opt):
        yield


def smoke():
    import restart

    if sys.argv[1] == "child":
        with patch.object(restart, "installation", sys.modules[__name__]):
            restart.child(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        assert sys.argv[1] == "smoke"
        # Run this smoke in its own two processes. Both repeat the package,
        # device and source checks. Only an isolated scratch directory is used.
        compare = variants.replacement(
            restart.compare, [("str(Path(__file__).resolve())", "str(entry)")], entry=Path(__file__).resolve()
        )
        compare("guarded_restart", SCORE)


if __name__ == "__main__":
    smoke()
