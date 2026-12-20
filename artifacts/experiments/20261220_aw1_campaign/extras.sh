#!/usr/bin/env bash
# One foreground GPU process per stage. Explicit success markers serve as the recovery boundary.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=artifacts/experiments/20261220_aw1_campaign
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage() {
  key=$1
  shift
  if test -s "$D/run/$key.ok";then return;fi
  echo "$(date) starting $key $*"
  .venv/bin/python -u -B "$D/$1.py" "${@:2}" >>"$D/run/$key.log" 2>&1 || { echo "Failed $key"; tail -20 "$D/run/$key.log";exit 1; }
  tail -2 "$D/run/$key.log"
  echo "$(date) passed $key" | tee "$D/run/$key.ok"
}
test -s "$D/run/judge_eyes.ok"
for tag in 11 01; do stage "ramp_$tag" ramp "$tag";done
for tag in 11 01; do stage "test_ramp_$tag" evaluate "ramp_$tag";done
stage judge_ramp ramp report
stage learn_warm temperature_only train
stage test_warm temperature_only test
stage judge_warm temperature_only report
stage motor_replication replicate
stage precision_check equal_eval motors ramp_11 live_00 live_10 ramp_01
stage all_windows full_choice
stage inherited inherited gpu
echo "$(date) campaign finished"
