#!/bin/bash
# Diagnosis 4 (routes) and the separating control (stage B's recipe without the read), then the fast-weights gradient
# alignment (20261126_surprise_evidence). One GPU job at a time, in order.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261126_frame_read
P=.venv/bin/python
log() { echo "$(date '+%F %T') $*" >> $E/routes_chain.log; }
log "start routes"
[ -f $E/routes_stageB_1000.json ] || $P -m artifacts.experiments.20261126_frame_read.routes p15 stageB:2000 stageB:1000 > $E/routes.log 2>&1 || { log "routes failed"; exit 1; }
log "routes done; control fine-tune"
$P -m artifacts.experiments.20261126_frame_read.control_no_read > $E/control_no_read.log 2>&1 || { log "control failed"; exit 1; }
log "control done; routes on the control"
$P -m artifacts.experiments.20261126_frame_read.routes noread:2000 noread:1000 > $E/routes_noread.log 2>&1 || { log "routes on control failed"; exit 1; }
log "routes on control done; gradient alignment"
$P -m artifacts.experiments.20261126_surprise_evidence.gradient_alignment 20 > artifacts/experiments/20261126_surprise_evidence/gradient_alignment.log 2>&1 || { log "gradient alignment failed"; exit 1; }
log "all done"
