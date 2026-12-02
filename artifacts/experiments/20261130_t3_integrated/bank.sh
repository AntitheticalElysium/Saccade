#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="$repo/.venv/bin/python"
while systemctl --user is-active --quiet saccade-t3-integrated-proof-1130.service; do sleep 8; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used <= 1350 && available >= 12582912 ))
failures=0
for steps in 64 256; do
  "$python" -m artifacts.experiments.20261130_t3_integrated.bank "$steps" > "$here/bank_$steps.log" 2>&1 || failures=$((failures+1))
  "$python" -m artifacts.experiments.20261130_t3_integrated.run train "$steps" 4 integrated device > "$here/carry_$steps.log" 2>&1 || failures=$((failures+1))
done
exit "$failures"
