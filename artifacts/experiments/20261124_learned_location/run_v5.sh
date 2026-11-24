#!/bin/bash
# The 11-24 evidence mechanism: replays on the fourth stage A's checkpoint (its operating point, then the stricter one),
# then the full stage A chain (run_chain.sh: stage A, gates, and stage B only if all four gates pass).
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261124_learned_location
log() { echo "$(date '+%F %T') $*" >> $E/chain.log; }
LOC_PARTS=$E/run/location_v4.pt GATES_OUT=gates_v5_replay.json .venv/bin/python -m artifacts.experiments.20261124_learned_location.location gates > $E/gates_v5_replay.log 2>&1 || { log "replay failed"; exit 1; }
log "replay done (theta 0.64)"
LOC_PARTS=$E/run/location_v4.pt THETA=0.90 GATES_OUT=gates_v5_replay_strict.json .venv/bin/python -m artifacts.experiments.20261124_learned_location.location gates > $E/gates_v5_replay_strict.log 2>&1 || { log "strict replay failed"; exit 1; }
log "strict replay done (theta 0.90)"
exec $E/run_chain.sh
