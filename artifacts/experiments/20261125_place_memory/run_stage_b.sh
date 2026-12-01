#!/bin/bash
# Stage B and its readings (PLAN): the read and the motion input fine-tuned into P1.5's denoiser, then readings 1
# (with the identity swap) and 4 at update 2000.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261125_place_memory
P=.venv/bin/python
L=artifacts.experiments.20261125_place_memory
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start stage B"
$P -m $L.world train > $E/stage_b.log 2>&1 || { log "stage B failed"; exit 1; }
log "stage B done"
$P -m $L.world readings 2000 > $E/readings.log 2>&1 || { log "readings failed"; exit 1; }
log "readings done"
