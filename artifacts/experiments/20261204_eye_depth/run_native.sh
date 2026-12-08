#!/usr/bin/env bash
set -euo pipefail
out=artifacts/experiments/20261204_eye_depth/run
package=artifacts.experiments.20261204_eye_depth
exec 9>artifacts/experiments/20261204_eye_runtime/run/gpu.lock
flock -w 1500 9
exec >"$out/native.log" 2>&1
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
(( used < 1000 )) || { printf 'GPU used %s MiB\n' "$used"; exit 1; }
.venv/bin/python -u -m "$package.timing" d8_native --label d8_native --prefill >"$out/timing_d8_native.log" 2>&1
.venv/bin/python -u -m "$package.parity" --arm d8_native
for split in natural event; do
    if ! compgen -G "$out/${split}_d?_empty.json" >/dev/null; then
        .venv/bin/python -u -m "$package.evaluate" "$split" --deep d8_native
    fi
done
