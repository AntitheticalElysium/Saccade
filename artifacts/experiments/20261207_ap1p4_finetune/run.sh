#!/bin/bash
# AP1-P4 fine-tune (CAER + eye) (PLAN.md). Resumable: train.py continues from run/world/latest.pt, so the unit restarts on
# failure (launch line in PLAN.md). Checks the GPU is otherwise idle before each start.
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run/world"
exec 9> "$here/run/gpu.lock"
flock -n 9
(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 ))
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date '+%F %T')" >> "$here/run/world/starts"
exec "$repo/.venv/bin/python" -m artifacts.experiments.20261207_ap1p4_finetune.train "$here/run/world" >> "$here/run/world/train.log" 2>&1
