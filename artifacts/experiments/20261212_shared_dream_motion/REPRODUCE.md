# Reproduction

Use the repository's pinned Python environment and the four slow worlds and qualified eyes in `../20261211_orthogonal_place/run/train_{ridge,mub_min}_{73034,94673}_96_16`. The native code at the start of the study was `c0b8337a`. The initial interventions and fixed evaluation roots were committed at `22a2383c`. All experiment controls live in this directory. Slow weights, classifier weights and corpus shards are local artifacts. Reported aggregate and per-request measurements are included.

```sh
pkg=artifacts.experiments.20261212_shared_dream_motion
export LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m "$pkg.preflight"
.venv/bin/python -m "$pkg.innovation_checks"
.venv/bin/python -m "$pkg.centering_check"
.venv/bin/python -m "$pkg.engine_forks"
.venv/bin/python -m "$pkg.judge_check"
for seed in 73034 94673; do
  for bank in ridge mub_min; do
    .venv/bin/python -m "$pkg.motion" "$bank" "$seed"
    .venv/bin/python -m "$pkg.visual_likelihood" "$bank" "$seed"
    .venv/bin/python -m "$pkg.calibrate" "$bank" "$seed"
    for kind in global remap identity; do
      .venv/bin/python -m "$pkg.train" "$bank" "$seed" "$kind" 384
    done
    for kind in none global remap identity; do
      .venv/bin/python -m "$pkg.screen" "$bank" "$seed" "$kind"
    done
  done
done
.venv/bin/python -m "$pkg.screen_stats"
.venv/bin/python -m "$pkg.matched_checks"
bash artifacts/experiments/20261212_shared_dream_motion/run_dreams.sh
.venv/bin/python -m "$pkg.screen_stats"
.venv/bin/python -m "$pkg.screen_ci"
.venv/bin/python -m "$pkg.report"
.venv/bin/python -m "$pkg.tables"
MPLCONFIGDIR=/tmp/saccade-shared-motion .venv/bin/python -m "$pkg.figure"
```

The extension is triggered using the initial four-arm screen. Existing completed checkpoints and dream files are reused. Running from an empty output directory requires first recreating the fixed screening manifest with `.venv/bin/python -m "$pkg.screen"`. The engine-fork verifier excludes a whole start's engine targets if its original-action pixel replay fails, and includes the first terminal frame while excluding all later engine targets. The main natural dreams never read those simulator continuations. For their counterfactual locations, previously observed terrain is an archived reference and actual unseen future pixels are unavailable. The recorded and engine branches provide full-image targets along their own executed trajectories.

Each row in a dream NPZ is one step on a shared tape, with the root episode, movement source, draw, horizon, committed and original displacement, inherited address load, common pose masks, gaze and sampled terminal. Method-specific columns contain inferred camera shifts, confidence, terrain counts on identical cells and pixel error sums. The whole episode, including both movement sources and repeated draws, is the bootstrap unit. For a paired writer difference on sampled archived cells, select `policy == "sample"`, sum each writer’s `correct_known`, take their difference and divide by the sum of the shared `archive` counts. Multiply by 100 for percentage points.
