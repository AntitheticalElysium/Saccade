#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pkg=artifacts.experiments.20261212_location_diagnosis
bash artifacts/experiments/20261212_location_diagnosis/run_crossed.sh
for pair in 'ridge ridge' 'mub_min ridge' 'mub_min mub_min'; do
 for drift in 1 0; do
  .venv/bin/python -m "$pkg.read_strength" $pair "$drift"
 done
done
for seed in 73034 94673; do
 for mode in ridge mub_min; do
  for policy in prior observed; do
   .venv/bin/python -m "$pkg.repair_path" "$mode" "$seed" "$policy"
  done
 done
done
for m in ridge mub_min; do
 .venv/bin/python -m "$pkg.native_repeat" "$m" 73034 1
done
