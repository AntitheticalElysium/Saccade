#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261214_shared_motion_variable
pkg=artifacts.experiments.20261214_shared_motion_variable
run_check(){
  local kind=$1
  shift
  echo "$(date +%T) $kind $*"
  .venv/bin/python -u -m "$pkg.$kind" "$@" >> "$d/run/$kind.log" 2>&1
}
run_check checks "$1"
bash "$d/run.sh" confirm "$1"
for seed in 73034 94673; do run_check fixed "$seed" "$1"; done
run_check evidence "$1"
echo "$(date +%T) done"
