#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261214_shared_motion_variable
pkg=artifacts.experiments.20261214_shared_motion_variable
for s in 73034 94673; do
    for a in native spatial; do
        for kind in fit screen; do
            echo "$(date +%T) $s $a $kind"
            .venv/bin/python -u -m "$pkg.$kind" "$s" "$a" contrast >> "$d/run/${kind}_${a}_${s}_contrast.log" 2>&1
        done
    done
done
