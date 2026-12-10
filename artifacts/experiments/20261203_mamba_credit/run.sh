#!/bin/bash
set -euo pipefail
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
base=artifacts/experiments/20261203_mamba_credit
mkdir -p "$base/run"
exec 9>"$base/run/lock"
flock -n 9
ulimit -c 0
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in baseline frozen open visual all; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  (( used < 1100 && available > 8388608 ))
  printf '%s\n' "$arm" > "$base/run/stage"
  .venv/bin/python -m artifacts.experiments.20261203_mamba_credit.run_native "$arm" > "$base/run/$arm.log" 2>&1
done
printf '%s\n' complete > "$base/run/stage"
