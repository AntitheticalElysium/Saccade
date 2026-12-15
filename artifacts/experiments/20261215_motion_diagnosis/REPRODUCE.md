# Reproducing the motion diagnosis

Run from the repository root, using the existing environment, Craftax corpus, sensor labels, pinned prior experiments and parent weights. The hash check uses 20261214_spatial_motion/run/verified.json. These are evaluations of two frozen adaptations. The only fitting here is of diagnostic sensor and occupancy readouts on TRAIN. The jobs stop at the end of each command.

## Score the archived arrays

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pkg=artifacts.experiments.20261215_motion_diagnosis
for task in metrics switch_stats checks trajectory attribute verify
do
    .venv/bin/python -B -m "$pkg.$task" || exit 1
done
.venv/bin/python -B -m "$pkg.trajectory" extra
.venv/bin/python -B -m "$pkg.attribute" extra
.venv/bin/python -B -m "$pkg.ranking" score
.venv/bin/python -B -m "$pkg.occupancy" score
.venv/bin/python -B -m "$pkg.stochastic" score
.venv/bin/python -B -m "$pkg.visibility" --occupancy
.venv/bin/python -B -m "$pkg.chart"
```

Verify also checks the source checkpoint hashes and original trajectory archives. Attribute accesses the Craftax sensor files to categorize obstacles. The plot uses the scored tables. Reported intervals are paired percentile intervals with 5,000 episode resamples. Multiple seeds, actions, cells and steps within an episode share a bootstrap weight. Intervals capture game sampling with these two checkpoints. Secondary breakdowns are exploratory.

## Regenerate from the parents

Use a fresh experiment output folder for an independent regeneration. Preserve existing evidence. The scripts use run/parts as a resumable batch cache. Keep the same batch sizes and GPU kernels throughout. The two seeds can run serially or in separate capped processes. Stages depend on the stage immediately above them.

```bash
taskset -c 2-6 .venv/bin/python -B -m "$pkg.forks"
.venv/bin/python -B -m "$pkg.replication" plan
taskset -c 2-5 .venv/bin/python -B -m "$pkg.stochastic"
.venv/bin/python -B -m "$pkg.occupancy" fit
for task in probe action head switch dream replication ranking occupancy
do
    for seed in 73034 94673
    do
        .venv/bin/python -B -m "$pkg.$task" "$seed" || exit 1
    done
done
```

Then score the arrays. The original study selected block six after inspecting TRAIN validation and a preliminary batch of 12 engine forks. The 192 extra DEV starts were locked before any predictions on that panel. The extra sensor substitutions query a shadow copy of the motion call, with no feedback into the dream. The raw real counterfactual renders and weights are local only. Engine labels, episode identities, per-step measurements and tables are included. No FINAL episode is used.
