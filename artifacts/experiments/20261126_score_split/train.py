"""The score split's fine-tune (PLAN.md step 2): the continued-optimizer stage B (20261126_frame_read/continued_stage_b.py:
the denoiser continuing P1.5's AdamW, the read's new weights at stage B's 1e-4) with one change, the split
(AGENT.md decision 6, "The score's two jobs learn from different cells"; world.py, den.score_split). Saves
run/denoiser_{1000,2000}.pt and run/train_log.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_score_split.train
"""
import importlib
from pathlib import Path

C = importlib.import_module("artifacts.experiments.20261126_frame_read.continued_stage_b")
W = C.W
HERE = Path(__file__).resolve().parent
_install = W.install


def install(den, parts, Bd):
    _install(den, parts, Bd)
    den.score_split = True                                               # the only change from continued_stage_b


if __name__ == "__main__":
    W.install = install
    C.RUN = HERE / "run"
    C.main()
