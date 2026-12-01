#!/bin/bash
# Part 2 chain: cost at AP1's lanes, then recall of true blocks at archived revisits (256 DEV episodes).
# fp32 with P symmetrised after each update matched fp64 exactly on the 32 longest DEV episodes (smoke, 1024, spatial).
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD
PY=.venv/bin/python
M=artifacts/experiments/20261128_memory_fit/memory.py
L=artifacts/experiments/20261128_memory_fit/logs
mkdir -p $L
$PY $M cost > $L/cost.log 2>&1
for nh in 342 1024 2048 4096; do $PY $M recall $nh spatial fp32sym > $L/recall_spatial_${nh}_fp32sym.log 2>&1; done
for nh in 1024 2048; do $PY $M recall $nh item fp32sym > $L/recall_item_${nh}_fp32sym.log 2>&1; done
$PY $M recall 1024 item fp64 > $L/recall_item_1024_fp64.log 2>&1
echo DONE > $L/done
