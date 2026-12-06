#!/usr/bin/env bash
set -euo pipefail

out=artifacts/experiments/20261204_eye_depth/run
package=artifacts.experiments.20261204_eye_depth
exec 9>artifacts/experiments/20261204_eye_runtime/run/gpu.lock
flock -w 90 9
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

wait_gpu() {
    local used
    for _ in {1..40}; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if (( used < 1000 )); then
            return 0
        fi
        sleep 3
    done
    printf 'GPU is still busy (%s MiB used)\n' "$used" >&2
    return 1
}
run_timing() {
    local arm=$1 label=$2
    shift 2
    wait_gpu || return
    .venv/bin/python -u -m "$package.timing" "$arm" --label "$label" "$@" >"$out/timing_$label.log" 2>&1 || return
    printf '%s timing complete\n' "$label"
}

exec >"$out/main.log" 2>&1
run_timing chooser base
for arm in d1 d2 d3 d4_empty d4 d2_prev; do
    run_timing "$arm" "${arm}_matched" || printf '%s timing failed\n' "$arm"
done
run_timing d4 d4_layout --layout || printf 'layout timing failed\n'
run_timing d4_empty d4_prefill --prefill || printf 'prefill timing failed\n'
run_timing chooser base_repeat
wait_gpu
.venv/bin/python -u -m "$package.parity"
for group in natural event; do
    wait_gpu
    .venv/bin/python -u -m "$package.evaluate" "$group"
done
