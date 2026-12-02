#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mod=artifacts.experiments.20261129_hybrid_finetune
mkdir -p "$here/run/logs"
py=$repo/.venv/bin/python
if [[ ${1:-train} == preflight ]]; then
  "$py" -m "$mod.check" > "$here/run/logs/check.log" 2>&1
  "$py" -m "$mod.train" smoke-base > "$here/run/logs/smoke_base.log" 2>&1
  "$py" -m "$mod.train" smoke > "$here/run/logs/smoke.log" 2>&1
  "$py" -m "$mod.train" eval-smoke start smoke_eval > "$here/run/logs/smoke_eval.log" 2>&1
  exit
fi
"$py" -m "$mod.train" train > "$here/run/logs/train.log" 2>&1
"$py" -m "$mod.train" eval start start > "$here/run/logs/eval_start.log" 2>&1
for update in 500 1000 2000 3000; do
  "$py" -m "$mod.train" eval "$here/run/model_$update.pt" "update_$update" > "$here/run/logs/eval_$update.log" 2>&1
  LOC_DEVICE=cpu "$py" -m "$mod.compare" "update_$update" > "$here/run/logs/compare_$update.log" 2>&1
done
touch "$here/run/done"
