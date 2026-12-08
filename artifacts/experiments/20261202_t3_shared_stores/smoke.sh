#!/bin/bash
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
while systemctl --user is-active --quiet saccade-t3-shared-pilot-1202.service; do sleep 6; done
[[ -s "$here/pilot.json" ]]
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( used <= 1350 && available >= 12582912 ))
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$repo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
runner=artifacts.experiments.20261202_t3_shared_stores
python="$repo/.venv/bin/python"
"$python" -m "$runner.check" > "$here/run/check.log" 2>&1
"$python" -m "$runner.run" eval-smoke clean > "$here/run/smoke-clean.log" 2>&1
"$python" -m "$runner.run" eval-smoke noisy > "$here/run/smoke-noisy.log" 2>&1
"$python" -m "$runner.dream" smoke > "$here/run/smoke-dream.log" 2>&1
printf 'smoke-complete\n' > "$here/run/stage"
