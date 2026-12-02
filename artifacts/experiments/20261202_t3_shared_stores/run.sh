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
runner=artifacts.experiments.20261202_t3_shared_stores.run

stage() {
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
  local tag=$1
  shift
  preflight
  stage "$tag"
  "$python" -m "$runner" "$@" > "$here/run/$tag.log" 2>&1
}

if [[ $1 == pilot ]]; then
  for steps in 64 256; do
    for count in 8 4 2; do
      tag="g$count-$steps-fp64"
      run "$tag" train "$count" "$steps" 6 fp64 "$tag"
    done
    tag="g4-$steps-value32"
    run "$tag" train 4 "$steps" 6 value32 "$tag"
  done
  LOC_DEVICE=cpu "$python" -m "$runner" pilot > "$here/run/pilot.log" 2>&1
  stage pilot-complete
elif [[ $1 == main ]]; then
  [[ -s "$here/pilot.json" ]]
  [[ ! -f "$here/run/main/model_500.pt" ]]
  run training train 4 64 3000 fp64 main
  for update in 500 1000 2000 3000; do
    run "eval-clean-$update" eval "$update" clean
  done
  for update in 500 1000 2000; do
    run "eval-eight-$update" reference "$update"
  done
  for update in 1000 3000; do
    run "eval-noisy-$update" eval "$update" noisy
  done
  stage dream-3000
  preflight
  "$python" -m artifacts.experiments.20261202_t3_shared_stores.dream > "$here/run/dream.log" 2>&1
  stage comparisons
  LOC_DEVICE=cpu "$python" -m artifacts.experiments.20261202_t3_shared_stores.compare > "$here/run/compare.log" 2>&1
  stage complete
elif [[ $1 == stores ]]; then
  # The store-count controls (12-02): eight and two stores trained like the four-store arm, then paired.
  [[ -s "$here/comparison.json" ]]
  for count in 8 2; do
    [[ ! -f "$here/run/main$count/model_500.pt" ]]
    run "training$count" train "$count" 64 3000 fp64 "main$count"
    for update in 500 1000 2000 3000; do
      run "eval$count-clean-$update" eval "$update" clean "$count"
    done
    for update in 1000 3000; do
      run "eval$count-noisy-$update" eval "$update" noisy "$count"
    done
    stage "dream$count"
    preflight
    "$python" -m artifacts.experiments.20261202_t3_shared_stores.dream "$count" > "$here/run/dream$count.log" 2>&1
  done
  stage store-comparison
  LOC_DEVICE=cpu "$python" -m artifacts.experiments.20261202_t3_shared_stores.compare stores > "$here/run/compare-stores.log" 2>&1
  stage stores-complete
else
  exit 2
fi
