#!/bin/bash
set -euo pipefail
# Model and corpus immutable. Each subprocess has its own CUDA context.
D=artifacts/experiments/20261221_phase5
for mode in origin restart warps; do
  /bin/bash "$D/job.sh" "rep-$mode" replay.py "$mode"
done
/bin/bash "$D/job.sh" binding binding.py
