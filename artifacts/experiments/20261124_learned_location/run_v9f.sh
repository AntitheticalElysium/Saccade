#!/bin/bash
# 11-25 (v9f): readings 3 and 4 at update 2,000 of stage B (v9e's fine-tune; reading 1 done, eval_2000.json). v9e's
# readings were killed by the 10 GB memory cap in reading 3 (it kept every episode's captured read features); they
# are now freed once their group is scored.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start (v9f)"
cmp -s $E/run/location_v2.pt $E/run/location_v9b.pt || { log "v9f: location_v2.pt is not the recalibrated ninth stage A"; exit 1; }
$P -m $L.world reading3 2000 > $E/world_reading3.log 2>&1 || { log "reading3 failed"; exit 1; }
log "reading3 done"
$P -m $L.world reading4 2000 > $E/world_reading4.log 2>&1 || { log "reading4 failed"; exit 1; }
log "chain exit 0"
