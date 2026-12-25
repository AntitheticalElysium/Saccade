#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
bash "$D/job.sh" switch-save restart.py save
bash "$D/job.sh" switch-replay restart.py replay
