#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
mkdir -p "$here/run"
exec 9>artifacts/experiments/20261204_eye_runtime/run/gpu.lock
flock -n 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used < 1000 && available > 6291456 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module=artifacts.experiments.20261204_eye_overhead
if (( $# == 0 )); then
    set -- pruned chooser check serial overlap
fi
failed=0
for mode in "$@"; do
    case "$mode" in
        pruned) .venv/bin/python -m artifacts.experiments.20261204_eye_runtime.bench --smoke --modes pruned,pruned_graph --output overhead_pruned > "$here/run/$mode.log" 2>&1 || failed=1 ;;
        chooser|graph|resident|foreach) .venv/bin/python -m "$module.updates" "$mode" > "$here/run/$mode.log" 2>&1 || failed=1 ;;
        check|serial|overlap) .venv/bin/python -m "$module.pipeline" "$mode" > "$here/run/$mode.log" 2>&1 || failed=1 ;;
        *) echo "Unknown mode $mode" >&2; failed=1 ;;
    esac
done
exit "$failed"
