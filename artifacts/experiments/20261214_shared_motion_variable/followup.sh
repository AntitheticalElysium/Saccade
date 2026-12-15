#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261214_shared_motion_variable
pkg=artifacts.experiments.20261214_shared_motion_variable
.venv/bin/python -u -m "$pkg.real_steps" >> "$d/run/real_steps.log" 2>&1
for seed in 73034 94673; do
  .venv/bin/python -u -m "$pkg.feedback" "$seed" >> "$d/run/feedback_${seed}.log" 2>&1 &
  if test "$seed" = 73034; then first=$!;else second=$!;fi
done
failures=0
wait "$first" || failures=$((failures+1))
wait "$second" || failures=$((failures+1))
test "$failures" -eq 0
