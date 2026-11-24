#!/bin/bash
# The 11-24 location-code and associative-retrieval amendment: stage A, its gates, and stage B (smoke, fine-tune,
# readings at 2,000) only if all four gates pass.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start (v9)"
$P -m $L.location stage_a > $E/stage_a_v9.log 2>&1 || { log "v9 stage-a failed"; exit 1; }
cp $E/run/location_v2.pt $E/run/location_v9.pt
log "v9 stage-a done"
GATES_OUT=gates_v9.json $P -m $L.location gates > $E/gates_v9.log 2>&1 || { log "v9 gates failed"; exit 1; }
pass=$($P -c "import json; g=json.load(open('$E/gates_v9.json'))['summary']['gates']; print(int(all(g.values())))")
log "v9 gates done, all pass: $pass"
[ "$pass" = "1" ] || { log "chain stops at the gates (PLAN)"; exit 0; }
$P -m $L.world smoke > $E/world_smoke.log 2>&1 || { log "world smoke failed"; exit 1; }
log "world smoke done"
$P -m $L.world train > $E/world_train.log 2>&1 || { log "world train failed"; exit 1; }
log "world train done"
$P -m $L.world readings 2000 > $E/world_readings.log 2>&1 || { log "readings failed"; exit 1; }
log "chain exit 0"
