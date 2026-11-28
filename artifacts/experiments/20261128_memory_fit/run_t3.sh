#!/bin/bash
# The per-cell memory re-run with the bookkeeping fix (Codex: out-of-map cells collided with edge cells), then
# World-T3's memory at view and block granularity, then its cost at AP1's shapes.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD LOC_DEVICE=cpu
PY=.venv/bin/python
D=artifacts/experiments/20261128_memory_fit
L=$D/logs/t3
mkdir -p $L
for nh in 342 1024 2048 4096; do $PY $D/memory.py recall $nh spatial fp32sym > $L/hash_spatial_${nh}.log 2>&1; done
$PY $D/memory.py recall 1024 item fp64 > $L/hash_item_1024_fp64.log 2>&1
for unit in view block; do
  for n in 256 512 1024 2048; do $PY $D/t3_memory.py recall $unit $n fp32sym > $L/t3_${unit}_${n}.log 2>&1; done
  $PY $D/t3_memory.py recall $unit 1024 fp64 > $L/t3_${unit}_1024_fp64.log 2>&1
done
$PY $D/t3_memory.py cost > $L/t3_cost.log 2>&1
echo DONE > $L/done
