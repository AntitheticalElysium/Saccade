"""Diagnosis after reading 1 failed its bars (RESULTS.md): is the shortfall the trained frame score's retrieval, or the
read itself?

The trained read fetches frames that show the drawn place for only 0.338 of surprising revisit cells, against 0.989 for
the starting score in check `coverage`. When a fetched frame shows the place, the gain is +0.458; when none does, it is
-0.019. The competing explanation is that the read can't use older frames (17-64 steps) even when they are fetched.

The separating control: the same trained world (denoiser, read, null, motion input all at update 2000), with the frame
score's learned part zeroed, so the score is its prior again (the entering share times the trained prior weight).
Reading 1 is rerun unchanged with all four variants.
- Retrieval is the culprit if coverage returns to about 0.98 and the 17-64 gain returns near the fixed stage B's
  +0.513.
- The read is the culprit at older lags if coverage returns but the 17-64 gain stays near zero.

Output: run_prior/eval_2000.json. The checkpoint is linked, not copied.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        -m artifacts.experiments.20261126_frame_read.prior_only
"""
import importlib

import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")


def main():
    out = W.HERE / "run_prior"
    out.mkdir(exist_ok=True)
    link = out / "denoiser_2000.pt"
    if not link.exists():
        link.symlink_to(W.HERE / "run" / "denoiser_2000.pt")
    W.RUN = out
    load = W.load_world

    def prior_only(update):
        model, cfg, parts = load(update)
        s = model.denoiser.mem_score
        with torch.no_grad():
            s.out.weight.zero_(); s.out.bias.zero_()
        print("score = prior only, weight", float(s.prior), flush=True)
        return model, cfg, parts
    W.load_world = prior_only
    W.reading1(2000)


if __name__ == "__main__":
    main()
