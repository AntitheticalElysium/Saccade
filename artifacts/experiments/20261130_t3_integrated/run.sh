#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
runner=artifacts.experiments.20261130_t3_integrated.run
python="$repo/.venv/bin/python"
preflight() {
  local used available
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  (( used <= 1350 && available >= 12582912 ))
}
for steps in 64 256; do
  preflight
  "$python" -m "$runner" train "$steps" 4 integrated > "$here/smoke_$steps.log" 2>&1
done
for path in integrated native; do
  preflight
  "$python" -m "$runner" train 64 128 "$path" > "$here/train_$path.log" 2>&1
  preflight
  "$python" -m "$runner" eval "$path" > "$here/eval_$path.log" 2>&1
done
LOC_DEVICE=cpu "$python" -m "$runner" compare > "$here/compare.log" 2>&1
