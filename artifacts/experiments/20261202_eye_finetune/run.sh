#!/bin/bash
# The eye fine-tune queue (PLAN.md). Launched by hand once the GPU is free: smoke, the eye arm, its readings, the
# matched chooser arm, its reading. Each stage checks the GPU is otherwise idle.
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
eye=artifacts.experiments.20261202_eye_finetune.eye
stage() { printf '%s\n' "$1" > "$here/run/stage.tmp"; mv "$here/run/stage.tmp" "$here/run/stage"; }
preflight() {
  local used available
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  (( used <= 1350 && available >= 12582912 ))
}
run() { local tag=$1; shift; preflight; stage "$tag"; "$python" -m "$eye" "$@" > "$here/run/logs/$tag.log" 2>&1; }

run smoke-eye train eye 3 smoke
run smoke-chooser train chooser 2 smoke
run smoke-readout readout start start smoke
run smoke-monitor monitor start start smoke
run train-eye train eye 2000
run readout-eye-2000 readout "$here/run/eye/model_2000.pt" eye_2000
run monitor-eye-2000 monitor "$here/run/eye/model_2000.pt" eye_2000
run monitor-start monitor start start
run readout-eye-500 readout "$here/run/eye/model_500.pt" eye_500
run readout-eye-1000 readout "$here/run/eye/model_1000.pt" eye_1000
run train-chooser train chooser 2000
run monitor-chooser-2000 monitor "$here/run/chooser/model_2000.pt" chooser_2000
run monitor-eye-1000 monitor "$here/run/eye/model_1000.pt" eye_1000
run monitor-chooser-1000 monitor "$here/run/chooser/model_1000.pt" chooser_1000
stage complete
