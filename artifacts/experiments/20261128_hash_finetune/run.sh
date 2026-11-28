#!/bin/bash
# Vector-HaSH fine-tune of P1.5 (PLAN.md): train, then the evaluation of the start and every save.
set -euo pipefail
REPO=/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
HERE=$REPO/artifacts/experiments/20261128_hash_finetune
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=$REPO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 11-29: fragmentation (0.3 GiB reserved, unused) caused an OOM at update 2
PY=$REPO/.venv/bin/python
mkdir -p $HERE/run/logs
cd $REPO
$PY -m artifacts.experiments.20261128_hash_finetune.hash train > $HERE/run/logs/train.log 2>&1
$PY -m artifacts.experiments.20261128_hash_finetune.hash eval start start > $HERE/run/logs/eval_start.log 2>&1
for u in 500 1000 2000 3000; do
  $PY -m artifacts.experiments.20261128_hash_finetune.hash eval $HERE/run/model_$u.pt update_$u > $HERE/run/logs/eval_$u.log 2>&1
done
touch $HERE/run/done
