#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
mkdir -p "$here/run"
exec 9>"$here/run/gpu.lock"
flock -n 9
ulimit -c 0
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used < 1000 && available > 8388608 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module=artifacts.experiments.20261203_sharp_allocation.compare
if [[ ${1:-} == --reward-controls ]]; then
    .venv/bin/python -m "$module" enriched --reward-grid > "$here/run/reward_grid.log" 2>&1
    exit
fi
.venv/bin/python -m "$module" regular --smoke > "$here/run/smoke.log" 2>&1
.venv/bin/python -m "$module" regular > "$here/run/regular.log" 2>&1
.venv/bin/python -m "$module" enriched > "$here/run/enriched.log" 2>&1
