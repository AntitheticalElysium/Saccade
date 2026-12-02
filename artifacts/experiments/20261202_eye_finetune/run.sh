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
from=${1:-preflight}                                     # resume: skip the stages before this one
run() { local tag=$1; shift; [[ $tag == "$from" ]] && from=; [[ -z $from ]] || return 0
        preflight; stage "$tag"; "$python" -m "$eye" "$@" > "$here/run/logs/$tag.log" 2>&1; }

run preflight preflight
run smoke-eye train eye 3 smoke
run smoke-chooser train chooser 2 smoke
run smoke-readout readout start start smoke
run smoke-habituation habituation start start smoke
run smoke-monitor monitor start start smoke
run train-eye train eye 3000
run readout-eye-3000 readout "$here/run/eye/model_3000.pt" eye_3000
run habituation-eye-3000 habituation "$here/run/eye/model_3000.pt" eye_3000
run monitor-eye-3000 monitor "$here/run/eye/model_3000.pt" eye_3000
run monitor-start monitor start start
run readout-start readout start start                     # the untrained eye on the full panel: the drive by category
run habituation-start habituation start start             # and the drive B - A before training (the mass is uniform)
run readout-eye-3000-windows readout "$here/run/eye/model_3000.pt" eye_3000      # 12-03: + per-window fields
run habituation-eye-3000-odds habituation "$here/run/eye/model_3000.pt" eye_3000  # 12-03: + log-odds
run train-chooser train chooser 3000
run readout-chooser-3000 readout "$here/run/chooser/model_3000.pt" chooser_3000
run monitor-chooser-3000 monitor "$here/run/chooser/model_3000.pt" chooser_3000
for u in 500 1000 2000; do
  run "readout-eye-$u" readout "$here/run/eye/model_$u.pt" "eye_$u"
  run "monitor-eye-$u" monitor "$here/run/eye/model_$u.pt" "eye_$u"
  run "readout-chooser-$u" readout "$here/run/chooser/model_$u.pt" "chooser_$u"
  run "monitor-chooser-$u" monitor "$here/run/chooser/model_$u.pt" "chooser_$u"
done
run habituation-eye-1000 habituation "$here/run/eye/model_1000.pt" eye_1000
stage complete
