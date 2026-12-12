#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p=artifacts/experiments/20261212_location_diagnosis
for s in 73034 94673; do
 for w in ridge mub_min; do
  for rs in '0 0' '1 1' '0 1' '1 0'; do
   .venv/bin/python -m artifacts.experiments.20261212_location_diagnosis.crossed "$w" "$s" "$w" $rs
  done
  other=ridge
  if [[ "$w" = ridge ]]; then other=mub_min; fi
  for rs in '0 0' '1 1'; do
   .venv/bin/python -m artifacts.experiments.20261212_location_diagnosis.crossed "$w" "$s" "$other" $rs
  done
 done
done
