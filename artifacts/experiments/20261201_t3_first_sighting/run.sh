#!/bin/bash
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in "$@"; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if (( used > 1350 || available < 12582912 )); then
    printf 'Preflight for %s found GPU %s MiB and host memory %s KiB\n' "$arm" "$used" "$available" >&2
    exit 1
  fi
  if [[ $arm == context-* ]]; then
    "$repo/.venv/bin/python" -m artifacts.experiments.20261201_t3_first_sighting.context "${arm#context-}" > "$here/$arm.log" 2>&1
  else
    "$repo/.venv/bin/python" -m artifacts.experiments.20261201_t3_first_sighting.probe "$arm" > "$here/$arm.log" 2>&1
  fi
done
