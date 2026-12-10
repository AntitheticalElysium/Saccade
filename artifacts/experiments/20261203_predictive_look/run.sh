#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
mkdir -p "$here/run"
exec 9>"$here/run/gpu.lock"
flock -n 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used < 1000 && available > 6291456 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=artifacts.experiments.20261203_predictive_look
if [[ ${1:-} == --full ]]; then
    .venv/bin/python -m "$base.bench" dev --full --smoke > "$here/run/smoke_full.log" 2>&1
    .venv/bin/python -m "$base.bench" dev --full > "$here/run/dev_full.log" 2>&1
    exit
fi
.venv/bin/python -m "$base.bench" dev --smoke > "$here/run/smoke.log" 2>&1
for split in train val dev; do
    .venv/bin/python -m "$base.bench" "$split" > "$here/run/$split.log" 2>&1
done
