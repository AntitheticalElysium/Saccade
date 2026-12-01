#!/bin/bash
# What the window (the cache) carries: the previous cells of still-camera frames split by whether their real token
# changed (routes.py, ROUTES_DYNAMIC=1). Runs after routes-chain-2 (one GPU job at a time).
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD ROUTES_DYNAMIC=1
E=artifacts/experiments/20261126_frame_read
while systemctl --user is-active --quiet routes-chain-2; do sleep 60; done
echo "$(date '+%F %T') start dynamic routes" >> $E/routes_chain.log
.venv/bin/python -m artifacts.experiments.20261126_frame_read.routes p15 stageB:2000 > $E/routes_dynamic.log 2>&1 \
  && echo "$(date '+%F %T') dynamic routes done" >> $E/routes_chain.log || echo "$(date '+%F %T') dynamic routes failed" >> $E/routes_chain.log
