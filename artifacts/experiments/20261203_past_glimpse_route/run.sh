#!/bin/bash
# The queue (PLAN.md): the cost runs, the route arm, then its readings. Each stage checks the GPU is otherwise idle.
# Resume from a stage: run.sh <tag>.
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run/logs"
exec 9> "$here/run/lock"
flock -n 9
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="$repo/.venv/bin/python"
mod=artifacts.experiments.20261203_past_glimpse_route.route
ckpt=artifacts/experiments/20261203_past_glimpse_route/run/route/chooser
stage() { printf '%s\n' "$1" > "$here/run/stage.tmp"; mv "$here/run/stage.tmp" "$here/run/stage"; }
idle() { (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 )); }
from=${1:-cost-off}
run() { local tag=$1; shift; [[ $tag == "$from" ]] && from=; [[ -z $from ]] || return 0
        idle; stage "$tag"; "$python" -m "$mod" "$@" > "$here/run/logs/$tag.log" 2>&1; }

run cost-off train 30 off smoke
mv "$here/run/off/smoke_chooser" "$here/run/off/cost_30" 2>/dev/null || true
run cost-on train 30 smoke
mv "$here/run/route/smoke_chooser" "$here/run/route/cost_30" 2>/dev/null || true
run cost-credit credit_timing 30
mv "$here/run/route/smoke_chooser" "$here/run/route/credit_30" 2>/dev/null || true
run train train 3000
for u in 1000 3000 500 2000; do
  run "monitor-$u" monitor "$ckpt/model_$u.pt" "route_$u"
  run "readout-$u" readout "$ckpt/model_$u.pt" "route_$u"
done
run monitor-start-route monitor start start_route
run readout-start-route readout start start_route
run readout-start-off readout start start_off off
stage done
