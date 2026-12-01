#!/bin/bash
# The user's two tests (11-26): the gradient noise ceiling (20261126_surprise_evidence), then stage B continuing P1.5's
# optimizer and its routes. One GPU job at a time, in order.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261126_frame_read
SE=artifacts/experiments/20261126_surprise_evidence
P=.venv/bin/python
log() { echo "$(date '+%F %T') $*" >> $E/continued_chain.log; }
log "start noise ceiling"
$P -m artifacts.experiments.20261126_surprise_evidence.gradient_noise_ceiling 20 > $SE/gradient_noise_ceiling.log 2>&1 && log "noise ceiling done" || log "noise ceiling failed"
log "start continued fine-tune"
$P -m artifacts.experiments.20261126_frame_read.continued_stage_b > $E/continued_stage_b.log 2>&1 || { log "continued fine-tune failed"; exit 1; }
log "continued done; routes"
$P -m artifacts.experiments.20261126_frame_read.routes continued:2000 continued:1000 > $E/routes_continued.log 2>&1 || { log "routes on continued failed"; exit 1; }
log "all done"
