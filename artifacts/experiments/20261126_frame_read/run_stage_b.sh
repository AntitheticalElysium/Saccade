#!/bin/bash
# Stage B and its readings (PLAN.md step 3): the frame read, the frame score and the motion input fine-tuned into P1.5's
# denoiser, then reading 1 (with the identity swap, the 8-frame read and the read's own account) and reading 4 at 2000.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261126_frame_read
P=.venv/bin/python
L=artifacts.experiments.20261126_frame_read
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
mkdir -p $E/run
log "start stage B"
$P -m $L.world train > $E/run/stage_b.log 2>&1 || { log "stage B failed"; exit 1; }
log "stage B done"
$P -m $L.world reading1 2000 > $E/run/reading1.log 2>&1 || { log "reading 1 failed"; exit 1; }
log "reading 1 done"
$P -m $L.world reading4 2000 > $E/run/reading4.log 2>&1 || { log "reading 4 failed"; exit 1; }
log "readings done"
