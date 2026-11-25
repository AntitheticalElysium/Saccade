#!/bin/bash
# Stage A and its gates (PLAN). Stage B waits for the optimisation and the benchmark.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261125_place_memory
P=.venv/bin/python
L=artifacts.experiments.20261125_place_memory
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
log "start stage A"
$P -m $L.place stage_a > $E/stage_a.log 2>&1 || { log "stage A failed"; exit 1; }
log "stage A done"
$P -m $L.place gates > $E/gates.log 2>&1 || { log "gates failed"; exit 1; }
log "gates done: $($P -c "import json; print(json.load(open('$E/gates.json'))['gates'])")"
