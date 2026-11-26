#!/bin/bash
# The plastic layer's premise test (PLAN.md), after the score split (one GPU job at a time): a 3-update smoke, the
# training, then the readings at 2000.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=$PWD/artifacts/experiments/20261126_plastic_layer
P=.venv/bin/python
L=artifacts.experiments.20261126_plastic_layer
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
while systemctl --user is-active --quiet score-split; do sleep 30; done
log "start smoke"
PL_RUN=run_smoke $P -m $L.train 3 > $E/smoke_train.log 2>&1 || { log "smoke training failed"; exit 1; }
$P -c "
import json; g = json.load(open('$E/run_smoke/train_log.json'))[-1]; print(g)
assert g['grad_norm'] > 0 and g['S_norm_mean'] > 0 and g['err_rms'] != 1.0, 'the layer does not learn or write'
" >> $E/smoke_train.log 2>&1 || { log "smoke check failed"; exit 1; }
PL_RUN=run_smoke $P -m $L.evaluate 3 1 > $E/smoke_evaluate.log 2>&1 || { log "smoke readings failed"; exit 1; }
log "smoke done"
log "start training"
$P -m $L.train > $E/train.log 2>&1 || { log "training failed"; exit 1; }
log "training done; readings"
$P -m $L.evaluate 2000 > $E/evaluate.log 2>&1 || { log "readings failed"; exit 1; }
log "all done"
