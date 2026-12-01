#!/bin/sh
# After train.py: the panel (three fetch rules), the bank (CPU), the noise-level split, then the plastic layer's
# forgetting-off food reading (20261126_plastic_layer/water_step.py, STEP_ALPHA1=1). One GPU job at a time.
R=/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
G=$R/artifacts/experiments/20261127_gumbel_fetch
cd $R
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$R
while systemctl --user is-active --quiet gumbel-fetch; do sleep 30; done
echo "$(date '+%F %T') training ended" >> $G/chain.log
LOC_DEVICE=cuda $R/.venv/bin/python -m artifacts.experiments.20261127_gumbel_fetch.evaluate panel gumbel_2000,gumbel_1000,prior_rank > $G/panel.log 2>&1 || { echo "$(date '+%F %T') panel failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') panel done" >> $G/chain.log
LOC_DEVICE=cpu CUDA_VISIBLE_DEVICES= $R/.venv/bin/python -m artifacts.experiments.20261127_gumbel_fetch.evaluate bank > $G/bank.log 2>&1 || echo "$(date '+%F %T') bank failed" >> $G/chain.log
LOC_DEVICE=cuda $R/.venv/bin/python -m artifacts.experiments.20261127_gumbel_fetch.level_split 2000 > $G/level_split.log 2>&1 || { echo "$(date '+%F %T') level split failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') level split done" >> $G/chain.log
LOC_DEVICE=cuda STEP_KIND=food STEP_ALPHA1=1 $R/.venv/bin/python -m artifacts.experiments.20261126_plastic_layer.water_step > $R/artifacts/experiments/20261126_plastic_layer/food_step_alpha1.log 2>&1 || { echo "$(date '+%F %T') food alpha1 failed" >> $G/chain.log; exit 1; }
echo "$(date '+%F %T') all done" >> $G/chain.log
