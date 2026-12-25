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
for step in replay_eval replay_dose replay_branch probe_11 verify_11 probe_direct verify_direct;do test -s "$D/run/$step.ok";done
grep -q '^finished motors 625' "$D/run/motors.log"
stage stream_check evaluate motors --smoke
stage test_motors evaluate motors
stage judge_motors analysis motor
for a in 11 00 10 01; do
  stage "learn_$a" adapt fit "$a" 64 4 256
done
for a in 11 00 10 01; do stage "test_$a" evaluate "live_$a";done
stage judge_factorial analysis cross
for a in direct endpoint late;do
  stage "learn_$a" adapt fit "$a" 64 4 256
done
for a in direct endpoint late;do stage "test_$a" evaluate "live_$a";done
stage judge_eyes analysis eyes
echo "$(date) campaign finished"
