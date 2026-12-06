#!/bin/bash
# After AP1-P4's unit has ended (inactive = success; failed = give up, the GPU stays free for inspection):
# the paper-form CAER continuation of v2 (500 updates), its probe and its sampled first frames.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 PYTHONPATH=. PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JAX_PLATFORMS=cpu
R=artifacts/experiments/20261206_steering_culprit/run
sleep 300
while true; do
  s=$(systemctl --user is-active saccade-ap1p-v4)
  [ "$s" = inactive ] && break
  [ "$s" = failed ] && { echo "v4 unit failed $(date +%H:%M); caer_paper not started" >> $R/chain.log; exit 0; }
  sleep 60
done
while pgrep -f "ap1_pacman_v4" > /dev/null; do sleep 30; done
(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 )) || { echo "GPU busy $(date +%H:%M); caer_paper not started" >> $R/chain.log; exit 0; }
echo "after v4: caer_paper start $(date '+%m-%d %H:%M')" >> $R/chain.log
.venv/bin/python -m artifacts.experiments.20261206_steering_culprit.pilot caer_paper > $R/pilot_caer_paper.log 2>&1
.venv/bin/python -m artifacts.experiments.20261206_steering_culprit.probe_key v2 $R/pilot_caer_paper/pilot_caer_paper.pt 2>&1 | grep "mean lambda" >> $R/chain.log
echo "caer_paper done $(date '+%m-%d %H:%M')" >> $R/chain.log
.venv/bin/python -m artifacts.experiments.20261206_steering_culprit.behaviour caer_paper > $R/behaviour_new.log 2>&1
echo "behaviour done $(date '+%m-%d %H:%M')" >> $R/chain.log
