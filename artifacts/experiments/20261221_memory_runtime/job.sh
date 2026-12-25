#!/bin/bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLCONFIGDIR=/tmp/saccade-p5-plot
D=artifacts/experiments/20261221_memory_runtime
name=$1
shift
exec >>"$D/run/$name.log" 2>&1
echo "start $(date) $*"
if nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1>600 {big=1} END {exit !big}';then echo "busy GPU";exit 1;fi
.venv/bin/python -u -B "$D/$@"
date |tee "$D/run/$name.ok"
