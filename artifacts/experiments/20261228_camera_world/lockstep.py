"""Use the verified movement-confidence graph and fixed-order derivative guard.
No changes to the installed kernels or the parent package.
"""

import pathlib
import hashlib
import sys
import stable
import scaled_live as G
import stages
import continuity as C
import ordered
from runtime import variants

HERE = pathlib.Path(__file__).resolve().parent


def provenance():
    more = [pathlib.Path(k.__file__) for k in (stable, ordered, ordered.ops)] + [HERE / "lockstep.py"]
    return dict(C.sources(), **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in more})


def replay(mode, arm):
    exercise = variants.replacement(
        C.exercise,
        [
            ('"restart-" + mark', '"stable-restart-" + mark'),
            ('"recovery_" + mark', '"stable_recovery_" + mark'),
        ],
        sources=provenance,
    )
    exercise(mode, arm)


if __name__ == "__main__":
    mode = sys.argv[1]
    with stable.use(), G.use("frozen"):
        if mode == "replay":
            replay(*sys.argv[2:])
        elif mode == "price":
            G.E.run(*sys.argv[2:])
        elif mode == "blocks":
            stages.price(*sys.argv[2:])
        else:
            raise ValueError()
    assert ordered.calls
