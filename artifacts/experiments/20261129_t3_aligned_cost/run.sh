#!/bin/bash
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pkg=artifacts.experiments.20261129_t3_aligned_cost
py=$repo/.venv/bin/python
failures=0
if [[ ${1:-all} != profile ]]; then
  "$py" -m "$pkg.replay" > "$here/read_replay.log" 2>&1 || failures=$((failures+1))
fi
for steps in 64 256; do
  for mode in off on compact; do
    "$py" -m "$pkg.train_cost" "$steps" "$mode" > "$here/profile_${steps}_${mode}.log" 2>&1 || failures=$((failures+1))
  done
done
exit "$failures"
