#!/bin/bash
# The score split (PLAN.md): the fine-tune, then the readings at the bars' updates. One GPU job at a time.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=$PWD/artifacts/experiments/20261126_score_split
P=.venv/bin/python
F=artifacts.experiments.20261126_frame_read
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
mkdir -p $E/run
log "start fine-tune"
$P -m artifacts.experiments.20261126_score_split.train > $E/run/train.log 2>&1 || { log "fine-tune failed"; exit 1; }
log "fine-tune done; coverage"
SCORE_RUN=$E/run $P -m $F.score_diag > $E/run/score_diag.log 2>&1 || { log "coverage failed"; exit 1; }
log "coverage done; reading 1"
$P -c "import importlib, sys; from pathlib import Path; W = importlib.import_module('$F.world'); W.RUN = Path('$E/run'); W.reading1(2000)" > $E/run/reading1.log 2>&1 || { log "reading 1 failed"; exit 1; }
log "reading 1 done; guards"
MJ_RUN=$E/run $P -m $F.memory_job > $E/run/memory_job.log 2>&1 || { log "guards failed"; exit 1; }
log "all done"
