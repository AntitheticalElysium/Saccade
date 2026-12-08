#!/bin/bash
# diagnose.py's stages once the GPU has been idle for 2 minutes. WORLD (dream.py) picks the run read: AP1-P by default,
# its log in run/diagnose.log; another world's in its own run/.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
log="$here/run/diagnose.log"
[[ -n "${WORLD:-}" ]] && log="$repo/artifacts/experiments/$WORLD/run/diagnose.log"
idle() { (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1000 )); }
n=0; while (( n < 4 )); do if idle; then n=$((n + 1)); else n=0; fi; sleep 30; done
echo "start $(date '+%F %T')" >> "$log"
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for stage in tokens fit rollouts report; do
  "$repo/.venv/bin/python" -m artifacts.experiments.20261204_ap1p_world_test.diagnose $stage >> "$log" 2>&1
done
echo "done $(date '+%F %T')" >> "$log"
