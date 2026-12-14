#!/usr/bin/env bash
# Run from project root on the local AP1 environment.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261214_shared_motion_variable
pkg=artifacts.experiments.20261214_shared_motion_variable
run_trial(){
  local kind=$1 seed=$2 arm=$3 tag=$4
  shift 4
  echo "$(date +%T) $kind $seed $arm $tag"
  .venv/bin/python -u -m "$pkg.$kind" "$seed" "$arm" "$@" >> "$d/run/${kind}_${arm}_${seed}_${tag}.log" 2>&1
}
case "$1" in
  initial)
    for arm in native spatial; do
      run_trial fit 73034 "$arm" original paired factual abstract
      run_trial screen 73034 "$arm" original paired factual abstract
    done;;
  protect)
    for arm in native spatial; do
      run_trial fit 73034 "$arm" anchored light anchor
      run_trial screen 73034 "$arm" anchored light anchor first early
    done;;
  confirm)
    for arm in native spatial; do
      run_trial fit 94673 "$arm" confirm factual paired "$2"
      run_trial screen 94673 "$arm" confirm factual paired "$2"
    done;;
  replay)
    for seed in 73034 94673; do
      .venv/bin/python -u -m "$pkg.matched" "$seed" "$2" >> "$d/run/replay_${seed}.log" 2>&1 &
      if test "$seed" = 73034; then first=$!;else second=$!;fi
    done
    failures=0
    wait "$first" || failures=$((failures+1))
    wait "$second" || failures=$((failures+1))
    test "$failures" -eq 0;;
  *) exit 2;;
esac
echo "$(date +%T) done"
