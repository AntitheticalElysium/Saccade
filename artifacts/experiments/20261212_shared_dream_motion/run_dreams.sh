#!/usr/bin/env bash
set -eu
p=artifacts/experiments/20261212_shared_dream_motion/run
pkg=artifacts.experiments.20261212_shared_dream_motion
export LOC_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Amended after the first input-only arm showed little counterfactual response.
if python -c 'import json,sys; d=json.load(open("artifacts/experiments/20261212_shared_dream_motion/run/selected.json")); sys.exit(max(d["criterion"].values())>=.5)' ; then
 for seed in 73034 94673; do
  for w in ridge mub_min; do
   for k in innovation stationary; do
    .venv/bin/python -m "$pkg.train" "$w" "$seed" "$k" 384
   done
   .venv/bin/python -m "$pkg.output_screen" "$w" "$seed"
  done
 done
 .venv/bin/python -m "$pkg.extension"
 .venv/bin/python -m "$pkg.matched_checks"
fi
choice=$(python -c 'import json; print(json.load(open("artifacts/experiments/20261212_shared_dream_motion/run/selected.json"))["candidate"])')
for seed in 73034 94673; do
 for panel in ordinary replicate load; do
   .venv/bin/python -m "$pkg.rollouts" "$seed" "$panel" "$choice" 2
 done
done
for spec in '73034 ridge' '94673 mub_min'; do
 read -r seed slow <<< "$spec"
 .venv/bin/python -m "$pkg.rollouts" "$seed" replicate "$choice" 1 none "$slow"
done
