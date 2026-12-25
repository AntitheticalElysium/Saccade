#!/usr/bin/env bash
# GPU phase check only. Never starts a live treatment.
set -eu
cd "$(git rev-parse --show-toplevel)"
D=artifacts/experiments/20261220_aw1_campaign
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_step() {
    log=$1
    shift
    if test -s "$D/run/$log.ok"; then return; fi
    echo "$(date) testing $*"
    .venv/bin/python -u -B "$D/$1.py" "${@:2}" >"$D/run/$log.log" 2>&1 || { tail -n 15 "$D/run/$log.log"; exit 1; }
    tail -2 "$D/run/$log.log"
    date >"$D/run/$log.ok"
}
test -s "$D/run/motors/latest.pt"
grep -q '^finished motors 625' "$D/run/motors.log"
run_step check_precision recover
run_step replay_branch branch_test cuda
run_step replay_dose dose cuda
run_step replay_eval evaluate motors --smoke
for tag in 11 direct; do
    run_step "probe_$tag" adapt pilot "$tag" 64 4 256
    run_step "verify_$tag" adapt resume "$tag" 64 4 256
done
echo "$(date) preflight passed"
