#!/bin/bash
# The world test's rollouts (dream.py), one arm after another; checks the GPU is otherwise idle.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run"
exec 9> "$here/run/gpu.lock"
flock -n 9
(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 ))
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in "$@"; do
  "$repo/.venv/bin/python" -m artifacts.experiments.20261204_ap1p_world_test.dream "$arm" >> "$here/run/$arm.log" 2>&1
done
