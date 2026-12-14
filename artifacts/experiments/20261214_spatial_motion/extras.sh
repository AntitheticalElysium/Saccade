#!/usr/bin/env bash
# Secondary checks, after the prespecified experiment. Independent of all reported dream weights.
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run=artifacts/experiments/20261214_spatial_motion/run
pkg=artifacts.experiments.20261214_spatial_motion
for seed in 73034 94673; do
    echo "$(date +%T) pathway $seed"
    .venv/bin/python -u -m "$pkg.pathway" "$seed" >> "$run/pathway_$seed.log" 2>&1
done
for arm in native spatial; do
    echo "$(date +%T) checkpoint 94673 $arm"
    .venv/bin/python -u -m "$pkg.timing" checkpoint 94673 "$arm" >> "$run/checkpoint_94673_$arm.log" 2>&1
done
for arm in plain spatial; do
    echo "$(date +%T) early $arm"
    .venv/bin/python -u -m "$pkg.early" "$arm" >> "$run/early_$arm.log" 2>&1
done
echo "$(date +%T) done"
