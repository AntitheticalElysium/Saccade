# Reproduction

Use the repository's pinned Python environment and the four slow worlds and frozen candidate eyes in `../20261211_orthogonal_place/run/train_{ridge,mub_min}_{73034,94673}_96_16`. The native code at the start of the study was `c0b8337a`. The initial interventions and fixed evaluation roots were committed at `22a2383c`. All experiment controls live in this directory. Slow weights, classifier weights and corpus shards are local artifacts. Reported aggregate and per-request measurements are included. The report command regenerates the expanded per-stratum bootstrap cache, run/paired.json, directly from those tapes.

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
.venv/bin/python -m "$pkg.rollouts" 73034 replicate visual 1 none mub_min
.venv/bin/python -m "$pkg.rollouts" 94673 replicate visual 1 none ridge
.venv/bin/python -m "$pkg.slow_control"
.venv/bin/python -m "$pkg.screen_stats"
.venv/bin/python -m "$pkg.screen_ci"
.venv/bin/python -m "$pkg.verify_tapes"
.venv/bin/python -m "$pkg.report"
.venv/bin/python -m "$pkg.pool"
.venv/bin/python -m "$pkg.overall"
.venv/bin/python -m "$pkg.provenance"
.venv/bin/python -m "$pkg.check_receipts"
.venv/bin/python -m "$pkg.trajectory_audit"
.venv/bin/python -m "$pkg.autonomous"
.venv/bin/python -m "$pkg.robustness"
MPLCONFIGDIR=/tmp/saccade-shared-motion .venv/bin/python -m "$pkg.decision_plot"
.venv/bin/python -m "$pkg.clock_dream"
.venv/bin/python -m "$pkg.tables"
.venv/bin/python -m "$pkg.summary_tables"
MPLCONFIGDIR=/tmp/saccade-shared-motion .venv/bin/python -m "$pkg.screen_figure"
MPLCONFIGDIR=/tmp/saccade-shared-motion .venv/bin/python -m "$pkg.figure"
```

The extension is triggered using the initial four-arm screen. Existing completed checkpoints and dream files are reused. Running from an empty output directory requires first recreating the fixed screening manifest with `.venv/bin/python -m "$pkg.screen"`. The engine-fork verifier excludes a whole start's engine targets if its original-action pixel replay fails, and includes the first terminal frame while excluding all later engine targets. The main natural dreams never read those simulator continuations. For their counterfactual locations, previously observed terrain is an archived reference and actual unseen future pixels are unavailable. The recorded and engine branches provide full-image targets along their own executed trajectories.

Each row in a dream NPZ is one step on a shared tape, with the root episode, movement source, draw, horizon, committed and original displacement, inherited address load, common pose masks, gaze and sampled terminal. Method-specific columns contain inferred camera shifts, confidence, terrain counts on identical cells and pixel error sums. The whole episode, including both movement sources and repeated draws, is the bootstrap unit. For a paired writer difference on sampled archived cells, select `policy == "sample"`, sum each writer’s `correct_known`, take their difference and divide by the sum of the shared `archive` counts. Multiply by 100 for percentage points.

For longer reads the evaluator publishes per-group shards atomically and locks each distinct file. We tried batching independent followers on one frozen backbone with repeated Gaussian noise. The full 16-step state and sample parity test failed, so the scored runs use separate denoiser evaluations for those followers. Independent quality panels can share the device within a capped worker; cap failures or already locked cases defer to the ordinary queue. Measure the optional per-step benchmark on an idle device, apart from the quality evaluations.


## Interpretation checks

The training checkpoints each have a candidate eye (version 65) and an earlier served copy (version 49). Following the preceding frozen comparison, this experiment uses version 65 with full learned sampling. This tests the candidate's behavior, without a claim of release qualification. The hashes and episode identifiers are in [the provenance receipt](run/provenance.json).

The comparison called `own_path` pairs each writer’s own movement-generating runs at draw zero, holding the starting state, command sequence and random-number schedule matched. Fixations, sampled rewards and termination signals can then differ between paths. Its camera endpoint integrates visual shifts, and its pose endpoint integrates sampled displacements. The raw original-video error on different paths evaluates trajectory replay. Only the shared-pose and verified alternative branches support image-quality comparisons. The first-divergence audit uses simulator state for diagnosis only.

The high-load panel is reported separately because a place code beyond the first 256 independent directions can mix stored evidence. The four swaps with fixed slow weights cover both trained backbones at both seeds. Each compares both writers with its slow weights held fixed, including the exact same reader, motion predictor, eye and visual-error model. The check has one sampled draw per source. The matched trained-world comparison has two.


The drivers and followers share the same original action sequence, and each paired comparison shares its motion and observation-control inputs. The original implementation seeds movement and the initial denoising draw from the same per-step seed with separate generator objects. These draws are matched across arms. Their statistical independence has not been established. Each ordinary cohort and the two address-load cohorts have disjoint roots. The alternative game trajectories reuse the high-load roots and their original keys.
