"""Opt in to the measured compute paths on the 99ac427d staging arm.
This module has no launch entry point. Start with the normal package
configuration and native readiness/resume checks. Only the staged shapes
and model are supported. This does not install the camera experiment.
"""

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import hashlib

from runtime import B, FAST, HERE, X, F, TR, M, AS, install, optimized, verify_parent
from saccade import gaze_rollout as GR, predictive_eye as PE

SCORE = "frame+panel+pair+batch+nograd+memo+cast+sight"
SOURCES = (
    "runtime.py",
    "frame.py",
    "heads.py",
    "panel.py",
    "cache_look.py",
    "segments.py",
    "sight.py",
    "sight.cu",
    "speedups.py",
    "installation.py",
    "readings.py",
    "quiet.py",
)


def additional():
    paths = [HERE / k for k in SOURCES] + [
        F / "warp.py",
        F / "measurements.py",
        X / "independent.py",
        X / "release.py",
    ]
    return {str(k.relative_to(B.ROOT)): hashlib.sha256(k.read_bytes()).hexdigest() for k in paths}


def signature(before):
    def enhanced(cfg):
        result = before(cfg)
        result["source_sha256"].update(additional())
        return result

    return enhanced


def mark(cfg, tag=SCORE):
    """Do this before creating a checkpoint. Never reinterpret a parent checkpoint."""
    assert cfg["implementation"]["mode"] == FAST
    cfg["implementation"]["learner"] = tag
    return cfg


def pin():
    B.provenance()
    TR.run_provenance = signature(TR.run_provenance)


@contextmanager
def chosen(tag=SCORE):
    assert tag == SCORE
    # During grading keep the original reference arithmetic for look and
    # charge measurement. The training instance keeps its compiled graph.
    verify_parent()
    import readings

    fields = [
        (M.Block, "forward"),
        (M.Block, "dense_time"),
        (M.Denoiser, "forward"),
        (M.Recollection, "forward"),
        (M.Belief, "forward"),
        (M.FunctionalMamba3, "forward"),
        (GR.Rollout, "__call__"),
        (AS, "_recall"),
    ]

    def clean(original):
        def score(*a, **kw):
            with ExitStack() as s:
                for obj, k, v in saved:
                    s.enter_context(patch.object(obj, k, v))
                return original(*a, **kw)

        return score

    with install(FAST):
        saved = [(who, k, getattr(who, k)) for who, k in fields]
        with (
            readings.evaluation("base", "reuse"),
            optimized(tag),
            patch.object(TR, "monitor", clean(TR.monitor)),
            patch.object(PE, "qualify", clean(PE.qualify)),
        ):
            yield
