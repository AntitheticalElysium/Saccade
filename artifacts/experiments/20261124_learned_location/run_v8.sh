#!/bin/bash
# The 11-24 amendment after the seventh stage A: the commit-gate fix alone on the frozen v7 checkpoint, then with the
# motion fix, each with its gates; stage B on the second only if all four of its gates pass.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
P=.venv/bin/python
L=artifacts.experiments.20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start (v8)"
$P -m $L.location stage_a_commit location_v7.pt > $E/stage_a_v8a.log 2>&1 || { log "v8a stage failed"; exit 1; }
cp $E/run/location_v2.pt $E/run/location_v8a.pt
GATES_OUT=gates_v8a.json $P -m $L.location gates > $E/gates_v8a.log 2>&1 || { log "v8a gates failed"; exit 1; }
log "v8a gates done, all pass: $($P -c "import json; g=json.load(open('$E/gates_v8a.json'))['summary']['gates']; print(int(all(g.values())))")"
$P -m $L.location stage_a_commit_motion location_v7.pt > $E/stage_a_v8b.log 2>&1 || { log "v8b stage failed"; exit 1; }
cp $E/run/location_v2.pt $E/run/location_v8b.pt
GATES_OUT=gates_v8b.json $P -m $L.location gates > $E/gates_v8b.log 2>&1 || { log "v8b gates failed"; exit 1; }
pass=$($P -c "import json; g=json.load(open('$E/gates_v8b.json'))['summary']['gates']; print(int(all(g.values())))")
log "v8b gates done, all pass: $pass"
[ "$pass" = "1" ] || { log "chain stops at the gates (PLAN)"; exit 0; }
$P -m $L.world smoke > $E/world_smoke.log 2>&1 || { log "world smoke failed"; exit 1; }
log "world smoke done"
$P -m $L.world train > $E/world_train.log 2>&1 || { log "world train failed"; exit 1; }
log "world train done"
$P -m $L.world readings 2000 > $E/world_readings.log 2>&1 || { log "readings failed"; exit 1; }
log "chain exit 0"
