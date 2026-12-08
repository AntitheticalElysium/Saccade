#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$repo/.venv/bin/python" -m artifacts.experiments.20261204_ap1p_world_test.probe > "$here/run/probe.log" 2>&1
