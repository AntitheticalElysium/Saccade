#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
exec 9>"$here/run/gpu.lock"
flock -n 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used < 1000 && available > 6291456 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m artifacts.experiments.20261203_predictive_look.track > "$here/run/tracking.log" 2>&1
