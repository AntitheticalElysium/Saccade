#!/bin/bash
# 11-25 (v9d, after an out-of-memory at update ~530: the cache is released between the memory phase and the backward): stage B on the ninth stage A's recalibrated checkpoint (all four gates passed), after the calibration-load device
# fix (the first run failed at update 100's running-calibration flush). Fine-tune, then readings at 2,000.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start (v9d)"
cmp -s $E/run/location_v2.pt $E/run/location_v9b.pt || { log "v9c: location_v2.pt is not the recalibrated ninth stage A"; exit 1; }
$P -m $L.world train > $E/world_train.log 2>&1 || { log "world train failed"; exit 1; }
log "world train done"
$P -m $L.world readings 2000 > $E/world_readings.log 2>&1 || { log "readings failed"; exit 1; }
log "chain exit 0"
