"""Use the low-overhead collection policy. Keep projections only at 256 steps.
Verify recovery across both schedules in separate guarded processes."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
import hashlib, sys
import lockstep
import continuity as C
import end_check as E
import scaled_live as L
import stable
import margin
from runtime import variants

HERE = Path(__file__).parent.resolve()


def provenance():
    extra = [Path(__file__), Path(margin.__file__)]
    return dict(lockstep.provenance(), **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in extra})


@contextmanager
def shadow():
    with stable.use(), L.use("frozen"), patch.object(L.scale.Scalar, "mode", "off"):
        step = E.chronology_step

        def choose(*a, **kwargs):
            n = a[8]
            assert n in (64, 256)
            with E.keep.projections() if n == 256 else nullcontext():
                return step(*a, **kwargs)

        with patch.object(E, "chronology_step", choose):
            yield


def run(mode):
    exercise = variants.replacement(
        C.exercise,
        [
            ('"restart-" + mark', '"economy-restart-" + mark'),
            ('"recovery_" + mark', '"economy_recovery_" + mark'),
        ],
        sources=provenance,
        gc=margin.Periodic(),
    )
    with shadow():
        exercise(mode, "rapid")


if __name__ == "__main__":
    run(sys.argv[1])
