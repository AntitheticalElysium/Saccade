#!/bin/bash
# Stage A's recognition parts (11-24 amendment), its gates, and only if all four gates pass (PLAN), stage B: the world
# smoke, the 2,000-update fine-tune and the readings at 2,000.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start"
$P -m $L.location stage_a > $E/stage_a_v2.log 2>&1 || { log "stage-a failed"; exit 1; }
log "stage-a done"
$P -m $L.location gates > $E/gates_v2.log 2>&1 || { log "gates failed"; exit 1; }
pass=$($P -c "import json; g=json.load(open('$E/gates_v2.json'))['summary']['gates']; print(int(all(g.values())))")
log "gates done, all pass: $pass"
[ "$pass" = "1" ] || { log "chain stops at the gates (PLAN)"; exit 0; }
$P -m $L.world smoke > $E/world_smoke.log 2>&1 || { log "world smoke failed"; exit 1; }
log "world smoke done"
$P -m $L.world train > $E/world_train.log 2>&1 || { log "world train failed"; exit 1; }
log "world train done"
$P -m $L.world readings 2000 > $E/world_readings.log 2>&1 || { log "readings failed"; exit 1; }
log "chain exit 0"
