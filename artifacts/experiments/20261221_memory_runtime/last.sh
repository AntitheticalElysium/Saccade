#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
F=scan+pack+eye+all+nofill+norm+inject+poly+compact+mirror
bash "$D/job.sh" final-monitor monitor_cost.py "$F" 64
bash "$D/job.sh" final-eye overhead.py
