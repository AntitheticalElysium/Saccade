#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
mkdir -p "$here/run"
exec 9>"$here/run/gpu.lock"
flock -n 9
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=artifacts.experiments.20261204_eye_closed_replay
if (( $# == 0 )); then
    set -- smoke cal natural event shuffle
fi
for split in "$@"; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( used < 1000 && available > 6291456 ))
    if [[ $split == smoke ]]; then
        .venv/bin/python -m "$base.replay" cal --smoke > "$here/run/smoke.log" 2>&1
    else
        .venv/bin/python -m "$base.replay" "$split" > "$here/run/$split.log" 2>&1
    fi
done
