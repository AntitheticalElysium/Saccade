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
base=artifacts.experiments.20261204_eye_runtime
case "${1:-eager}" in
    eager) .venv/bin/python -m "$base.bench" --modes native,safe,layout --output final_eager ;;
    graph) .venv/bin/python -m "$base.bench" --modes graph --output graph_profile ;;
    train) .venv/bin/python -m "$base.update_bench" "${@:2}" ;;
    exploratory) .venv/bin/python -m "$base.bench" --modes native,split,fast,masked --output alternatives ;;
    *) echo "Use eager, graph, train or exploratory." >&2; exit 2 ;;
esac
