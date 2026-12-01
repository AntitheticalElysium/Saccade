#!/bin/bash
# The 11-24 amendment after the sixth stage A: stage A (fixed motion model, tracking, held-out calibration), its gates,
# the gates again with tracking off (isolating tracking), then stage B only if all four gates passed.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start (v7)"
$P -m $L.location stage_a > $E/stage_a_v2.log 2>&1 || { log "stage-a failed"; exit 1; }
log "stage-a done"
GATES_OUT=gates_v7.json $P -m $L.location gates > $E/gates_v7.log 2>&1 || { log "gates failed"; exit 1; }
pass=$($P -c "import json; g=json.load(open('$E/gates_v7.json'))['summary']['gates']; print(int(all(g.values())))")
log "gates done, all pass: $pass"
VO=0 GATES_OUT=gates_v7_no_tracking.json $P -m $L.location gates > $E/gates_v7_no_tracking.log 2>&1 || { log "no-tracking replay failed"; exit 1; }
log "no-tracking replay done"
[ "$pass" = "1" ] || { log "chain stops at the gates (PLAN)"; exit 0; }
$P -m $L.world smoke > $E/world_smoke.log 2>&1 || { log "world smoke failed"; exit 1; }
log "world smoke done"
$P -m $L.world train > $E/world_train.log 2>&1 || { log "world train failed"; exit 1; }
log "world train done"
$P -m $L.world readings 2000 > $E/world_readings.log 2>&1 || { log "readings failed"; exit 1; }
log "chain exit 0"
