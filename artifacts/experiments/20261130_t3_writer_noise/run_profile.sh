#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
for job in saccade-t3-writer-noise-1130 saccade-t3-alignment-index-1130; do
  while systemctl --user is-active --quiet "$job.service"; do sleep 8; done
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used <= 1300 && available >= 12582912 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
failures=0
for n in 64 256; do
  for arm in off detached full; do
    "$repo/.venv/bin/python" -m artifacts.experiments.20261130_t3_writer_noise.profile "$n" "$arm" > "$here/profile_${arm}_${n}.log" 2>&1 || failures=$((failures+1))
  done
done
exit "$failures"
