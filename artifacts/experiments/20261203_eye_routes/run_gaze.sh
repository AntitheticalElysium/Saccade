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
(( used < 1050 && available > 8388608 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
module=artifacts.experiments.20261203_eye_routes.gaze
.venv/bin/python -m "$module" dev --smoke --compact > "$here/run/gaze_smoke.log" 2>&1
for split in train val dev fit; do
  if [[ $split == fit || ! -s "$here/run/$split.npz" ]]; then
    .venv/bin/python -m "$module" "$split" --compact > "$here/run/gaze_$split.log" 2>&1
  fi
done
