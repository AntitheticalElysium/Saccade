#!/bin/bash
# The parity readings (PLAN.md), serially: reference, training, context.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for mode in "${@:-reference training context}"; do
  for m in $mode; do
    printf '%s\n' "$m" > "$here/run/stage"
    "$repo/.venv/bin/python" -m artifacts.experiments.20261203_place_canonical.parity "$m" > "$here/run/$m.log" 2>&1
  done
done
printf 'complete\n' > "$here/run/stage"
