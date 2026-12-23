#!/usr/bin/bash
# The writer's credit (PLAN.md): both arms, then the readings, then nothing.  systemd-run --user --unit=writer-credit -p MemoryMax=20G bash run.sh
# Never edit this file while its unit runs: Bash reads a script as it goes.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
set -o pipefail
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
E=artifacts/experiments/20261223_writer_credit PY=.venv/bin/python OUT=$HOME/.cache/saccade_runs/20261223_writer_credit; mkdir -p $OUT
stop() { echo "$(date '+%d %b %H:%M') STOPPED: $*"; exit 1; }
CUDA_VISIBLE_DEVICES= $PY $E/test_credit.py | tail -1 || stop "the mechanism is not exact"
for arm in far near; do
  $PY -u $E/train.py $arm >> $OUT/$arm.out 2>&1 || stop "$arm ($arm.out)"      # a finished run of exactly this code is kept; anything else stops here
  echo "$(date '+%d %b %H:%M') trained: $arm"
done
for q in "start artifacts/saccade_ap15/p1_world1/ckpt_10.pt" "near $OUT/near/ckpt_02.pt" "far $OUT/far/ckpt_02.pt"; do
  set -- $q; $PY -u $E/read.py measure $2 $1 >> $OUT/read.out 2>&1 || stop "the reading of $1 (read.out)"
done
$PY $E/read.py report | tee $E/results.txt
