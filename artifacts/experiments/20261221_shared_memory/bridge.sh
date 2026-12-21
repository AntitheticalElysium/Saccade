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
stage historical historic
stage old_fit_smoke bridge smoke
stage percept_controls codes percept+none:53782 percept+pooled:53782 percept+silent:53782 percept+latent:53782 percept+softmax:53782
stage prior_reader bridge legacy:53782 legacy+only:53782 legacy+bin:53782
stage coding codes percept+scalar:53782 code+standard:53782 code+coarse:53782 code+continuous:53782 code+wave:53782 code+table:53782
echo "$(date) campaign finished"
