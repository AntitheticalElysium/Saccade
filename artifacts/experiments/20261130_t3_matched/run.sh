#!/bin/bash
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run"
exec 9> "$here/run/lock"
flock -n 9
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="$repo/.venv/bin/python"
runner=artifacts.experiments.20261130_t3_matched.run

set_stage() {
  printf '%s\n' "$1" > "$here/run/stage.tmp"
  mv "$here/run/stage.tmp" "$here/run/stage"
}

preflight() {
  local used available
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  (( used <= 1350 && available >= 12582912 ))
}

run() {
  local path=$1
  shift
  preflight
  "$python" -m "$runner" "$@" > "$here/run/$path.log" 2>&1
}

if [[ $1 == preflight ]]; then
  set_stage route-parity
  run route-parity parity
  set_stage dormant-control
  run empty empty
  set_stage cold-smoke
  run smoke smoke
  LOC_DEVICE=cpu "$python" -m "$runner" preflight
  set_stage ready
elif [[ $1 == main ]]; then
  [[ -s "$here/run/preflight.json" && -s "$here/run/route_parity.json" ]]
  set_stage training
  run train train
  for update in 500 1000 2000 3000; do
    set_stage "clean-dev-$update"
    run "eval_clean_$update" eval "$update" clean
  done
  for update in 1000 3000; do
    set_stage "noisy-dev-$update"
    run "eval_noisy_$update" eval "$update" noisy
  done
  set_stage self-fed-3000
  run dream dream
  set_stage comparisons
  LOC_DEVICE=cpu "$python" -m "$runner" compare > "$here/run/compare.log" 2>&1
  set_stage complete
else
  exit 2
fi
