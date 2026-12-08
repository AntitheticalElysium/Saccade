#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in clean noisy signal ramp; do
  "$repo/.venv/bin/python" -m artifacts.experiments.20261130_t3_writer_noise.replay "$arm" > "$here/$arm.log" 2>&1
done
LOC_DEVICE=cpu "$repo/.venv/bin/python" -m artifacts.experiments.20261130_t3_writer_noise.replay compare > "$here/compare.log" 2>&1
