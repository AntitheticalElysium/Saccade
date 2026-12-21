#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_phase5
bash "$D/job.sh" steady-fit fit.py --fixed-kernels steady
bash "$D/job.sh" steady-score judge.py forecast:steady visual:steady
bash "$D/job.sh" steady-hold independent.py retention
