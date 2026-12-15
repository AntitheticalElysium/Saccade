# Reproduction

All commands start at the project root. Use the same local AP1 corpus, checkpoints and previous motion study. The parent code is [18966062](../20261214_spatial_motion/REPRODUCE.md). The candidate, first screen and decision criteria were committed as `4ea49025` before fitting the confirmation seed and opening the new long dreams. The initial CLI commands are grouped in the included scripts. Use an isolated checkout with this experiment's empty run directory if retraining. The scripts deliberately reuse completed outputs.

The matched and diagnostic arrays are tracked. The generated weights are under `run/{native,spatial}_{73034,94673}_anchor.pt` in this workspace. A local replay may also require the parent's ignored checkpoints, fitted readers, eye weights and the preceding alternative game archive. No code is installed into canonical Saccade.

## CPU scoring from the saved arrays

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
pkg=artifacts.experiments.20261214_shared_motion_variable
.venv/bin/python -m "$pkg.evidence" anchor
.venv/bin/python -m "$pkg.stats" --default-kernels
.venv/bin/python -m "$pkg.stats"
.venv/bin/python -m "$pkg.feedback_stats"
.venv/bin/python -m "$pkg.chart"
```

With the local weight files and project data also run `python -m "$pkg.audit"` and `python -m "$pkg.real_steps" --join` with the project environment. The audit independently recounts the endpoints and checks the identity of training and evaluation data, the parent weights and the four new fitted layers. It also classifies the first departure from recorded motion. The score files give means in the order listed in their header. Each difference is point estimate, lower and upper paired episode-bootstrap limits. Rates use percentage-point differences. Pixel error and NLL use relative percentage differences.

## Full execution with CUDA

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LOC_DEVICE=cpu JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261214_shared_motion_variable
pkg=artifacts.experiments.20261214_shared_motion_variable
mkdir -p "$d/run"
bash "$d/run.sh" initial
.venv/bin/python -m "$pkg.labels"
bash "$d/run.sh" protect
bash "$d/validation.sh" anchor
bash "$d/run.sh" replay anchor
.venv/bin/python -m "$pkg.reproduce" 73034
.venv/bin/python -m "$pkg.reproduce" 73034 --stages
.venv/bin/python -m "$pkg.pinned" 73034 4 2 1 1
bash "$d/followup.sh"
bash "$d/cells.sh"
.venv/bin/python -m "$pkg.cell_stats"
```

Use the CPU scoring commands after execution. Both main workers are capped. In the study the independent kernel and feedback checks ran during spare capacity, outside the timing measurements. Use the scripts sequentially here.

## Reproducing archived controls

The ordinary and high-load panels are reused development evidence, not new test data. The previous scripts saved the actual movement, fixation, terminal bit and all baseline score fields, not the sampled scalar reward itself. The current replay asserts equality of fixation, **reward** and termination across the five methods at every step. Diffusion seeds, initial states and the shared movement are checked separately. The archival audit compares every field saved in the earlier files. The two new drivers intentionally add paths outside the previous archive.

The installed Mamba-3 implementation autotunes kernel layouts. The explicit deterministic environment variable alone did not make all processes identical on this device. The initial comparison is retained in `run/sensitivity.json`. To recover the previous trajectory for the differing seed, I varied launch parameters on the *native parent only*, checking the first four RGB error values against the archive. The first matching configuration used four SISO warps, two angle warps and one stage for both. This is local to the worker. No installed package was edited. The separately pinned replay for 73034 is under `run/pinned/`. The other seed used its original matching worker. The main comparison prefers this set. The score code also computes separate subsets for identical movement paths, identical recorded inputs and wholly identical saved rows. A different machine or compiler can still choose different floating-point reductions. Verify the receipts before treating a new rerun as identical.

## Engineering checks

The first context-builder smoke exposed an empty-prefix indexing assumption in the chunk solver. I supplied the normal eight masked prefix entries and dropped those entries from the adapter cache. The forecast-only check revealed a maximum absolute 1.91e−6 difference on FP32 ridge values after changing future positions, which changes donor grouping. Current/future pixel and outcome replacement alone was bit-identical. All previous keys and values, belief and projected record were exact in both checks. [Checks for native](run/check_73034_native.json) and [spatial](run/check_73034_spatial.json) include a disabled-layer parity check, an independent future-free sample, unchanged prefix stores and pass counts.


## Bounded follow-up

After the primary tests and the failure analysis, run the follow-up on the same hardware with the earlier environment variables.

```bash
.venv/bin/python -m "$pkg.changes"
.venv/bin/python -m "$pkg.reproduce" 94673 --stages
bash "$d/contrast.sh"
bash "$d/compare.sh"
.venv/bin/python -m "$pkg.contrast_stats"
.venv/bin/python -m "$pkg.lesion"
.venv/bin/python -m "$pkg.changes" --follow
```

[contrast_replay.py](contrast_replay.py) regenerates the original three drivers and the three new ones. Only the leading frozen world and the new branches need to run on each path. [contrast_stats.py](contrast_stats.py) checks all logged fields of the historical leading world against the archive before joining its frozen followers. It never scores an unmeasured frozen follower on a new path. In this replay the SISO/angle warp counts were pinned to 4/2 and 4/4 for seeds 73034 and 94673 respectively, with one stage each. The parameterization and command-class lesion are separate from the previously locked results.

[changes.py](changes.py) uses actual position and terrain for scoring only. At the first disagreement between sampled and real displacement it asks whether the agent tried to enter a tile whose label changed during the immediately preceding stationary step. Denominators of at-risk moves depend on when each trajectory first departs. For the fixed comparisons use the number of original trajectories. Counts on later steps are conditioned on surviving earlier ones.
