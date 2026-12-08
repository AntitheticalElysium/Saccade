#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="$repo/.venv/bin/python"

preflight() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  (( used <= 1450 && available >= 12582912 ))
}

if [[ $1 == index ]]; then
  preflight
  "$python" -m artifacts.experiments.20261130_t3_direct_index.replay > "$repo/artifacts/experiments/20261130_t3_direct_index/replay.log" 2>&1
else
  while systemctl --user is-active --quiet saccade-t3-direct-index-1130.service; do sleep 8; done
  preflight
  "$python" -m artifacts.experiments.20261130_t3_one_pass.check > "$here/parity.log" 2>&1
  preflight
  "$python" -m artifacts.experiments.20261130_t3_one_pass.train 64 160 warm ramp > "$here/train_ramp.log" 2>&1
  for config in 'start noise' 'end noise' 'end clean'; do
    preflight
    read -r arm writer <<< "$config"
    "$python" -m artifacts.experiments.20261130_t3_one_pass.evaluate "$arm" "$writer" > "$here/eval_${arm}_${writer}.log" 2>&1
  done
  LOC_DEVICE=cpu "$python" -m artifacts.experiments.20261130_t3_one_pass.evaluate compare > "$here/compare.log" 2>&1
fi
