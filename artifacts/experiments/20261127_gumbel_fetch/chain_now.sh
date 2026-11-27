#!/bin/sh
# The user (11-27): the update-1000 checkpoint already shows the drift, so the diagnostics run now on the checkpoints
# we have (training stopped at about update 1400; selector_1000.pt kept). Order: the noise-level split (why the loss
# prefers view share), the panel (update 1000 and the starting rule), then the plastic layer's forgetting-off food
# reading. One GPU job at a time.
R=/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
G=$R/artifacts/experiments/20261127_gumbel_fetch
cd $R
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$R LOC_DEVICE=cuda
echo "$(date '+%F %T') start (training stopped by the user's call)" >> $G/chain.log
$R/.venv/bin/python -m artifacts.experiments.20261127_gumbel_fetch.level_split 1000 > $G/level_split.log 2>&1 || { echo "$(date '+%F %T') level split failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') level split done" >> $G/chain.log
$R/.venv/bin/python -m artifacts.experiments.20261127_gumbel_fetch.evaluate panel gumbel_1000,prior_rank > $G/panel.log 2>&1 || { echo "$(date '+%F %T') panel failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') panel done" >> $G/chain.log
STEP_KIND=food STEP_ALPHA1=1 $R/.venv/bin/python -m artifacts.experiments.20261126_plastic_layer.water_step > $R/artifacts/experiments/20261126_plastic_layer/food_step_alpha1.log 2>&1 || { echo "$(date '+%F %T') food alpha1 failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') all done" >> $G/chain.log
