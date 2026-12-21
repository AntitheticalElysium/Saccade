#!/usr/bin/env bash
# One foreground GPU process per stage. Explicit success markers serve as the recovery boundary.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=artifacts/experiments/20261221_shared_memory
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
stage parity study parity
stage screen study fact:53782 none:53782 percept:53782 percept+perceptkey:53782 viewkey:53782 viewkey+percept:53782 scalar:53782 identity:53782 independent:53782 learned:53782 field:53782 latent:53782 delta:53782 sensor:53782 joint:53782 silent:53782
echo "$(date) campaign finished"
