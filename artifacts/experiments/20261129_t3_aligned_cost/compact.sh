#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
while systemctl --user is-active --quiet saccade-t3-aligned-check-1129.service; do
  sleep 8
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used <= 1300 && available >= 12582912 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for steps in 64 256; do
  "$repo/.venv/bin/python" -m artifacts.experiments.20261129_t3_aligned_cost.train_cost "$steps" compact > "$here/profile_${steps}_compact.log" 2>&1
done
