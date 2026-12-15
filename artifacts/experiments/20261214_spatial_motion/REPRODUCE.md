# Reproducing the matched experiment

All commands start at the repository root. This uses local training data, the previous ridge and motion checkpoints, the learned camera calibration, and the previous panel and alternative-game archives. The previous world modules are from commit `268ac593`. The predeclared training patch and plan were first committed in `a294fe16`. The code never installs the experiment in canonical Saccade.

The small receipts, notes, timing logs, six dream panels and intervention arrays are tracked. World, optimizer, probe and movement weights, raw fixation tapes and partial results stay local. On a checkout with only these receipts the analysis can run without a GPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
pkg=artifacts.experiments.20261214_spatial_motion
for stage in check_stats stats conflict secondary price figure; do
    .venv/bin/python -m "$pkg.$stage" || break
done
```

The primary estimates in [run/results.json](run/results.json) use arrays in the order native, spatial, correction. Differences have three entries, estimate and paired lower and upper bounds. Rates are fractions, differences are percentage points and RGB, fine and reward NLL differences are relative percent. The two eye-trained continuations from each checkpoint are paired over the same training exposure. The treatment changes what the frozen serving head sees. The training fixations are allowed to change. In replay the three methods share every movement, sampled outcome, gaze and noise draw within each trajectory.

For an independent training replay use an isolated copy with a new empty output directory named `run` beside the scripts. Keep all parent experiment archives available at their original relative paths. Preserve the current results. A complete fresh execution requires a CUDA GPU, local dependencies, corpus and parent weight files. Do not mix fresh weights and cached results. The commands perform no production launch.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pkg=artifacts.experiments.20261214_spatial_motion
d=artifacts/experiments/20261214_spatial_motion
mkdir -p "$d/run"
.venv/bin/python -m "$pkg.parity"
.venv/bin/python -m "$pkg.check_inputs"
.venv/bin/python -m "$pkg.train" 73034 plain --short 40 --long 12
.venv/bin/python -m "$pkg.train" 73034 native
.venv/bin/python -m "$pkg.train" 73034 spatial
.venv/bin/python -m "$pkg.train" 94673 spatial
.venv/bin/python -m "$pkg.train" 94673 native
for seed in 73034 94673; do .venv/bin/python -m "$pkg.calibrate" "$seed"; done
bash "$d/measure.sh"
bash "$d/extras.sh"
for stage in cost check_stats stats conflict secondary verify price figure; do
    .venv/bin/python -m "$pkg.$stage"
done
```

The initial 40 + 12 plain run is a timing smoke. The actual paired overhead compares forks from identical populated training states, order reversed for the second seed. The first execution calibrated each completed set of weights on CPU during subsequent training. The timing forks ran on an otherwise idle GPU. The two quality workers ran simultaneously only after the clocks, with separate model state, caps of 2 GiB each, separate checkpoints and the same fixed evaluation seeds. The extra measurement process then ran alone. The 248-step early training replay uses warmed weights and a new untrained eye to price the packet shapes. After an actual first fit the last 32 steps in those two private timing forks serve the fitted head solely for timing. These forks provide no quality evidence. The full-sized release tests use the real guard on the measured 280-update models. [verify.py](verify.py) and [cost.py](cost.py) require the untracked intermediate training files. The main analysis scripts can recompute the reported evidence directly from the tracked files.
