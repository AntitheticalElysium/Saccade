#!/bin/bash
# diagnose.py's GPU stages, after Codex's eye-adaptation unit has finished and the GPU has been idle for 2 minutes
# (its guard aborts an arm if the GPU holds more than 1 GB, so nothing of ours may overlap it).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
idle() { (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1000 )); }
while systemctl --user is-active --quiet saccade-eye-adaptation-matched-1204; do sleep 60; done
n=0; while (( n < 4 )); do if idle; then n=$((n + 1)); else n=0; fi; sleep 30; done
echo "start $(date '+%F %T')" >> "$here/run/diagnose.log"
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for stage in tokens fit rollouts; do
  "$repo/.venv/bin/python" -m artifacts.experiments.20261204_ap1p_world_test.diagnose $stage >> "$here/run/diagnose.log" 2>&1
done
echo "done $(date '+%F %T')" >> "$here/run/diagnose.log"
