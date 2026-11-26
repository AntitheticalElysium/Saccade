#!/bin/bash
# The memory-job diagnostic after event-gradients (one GPU job at a time): a 3-chunk smoke, then the full run.
set -u
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD
E=artifacts/experiments/20261126_frame_read
while systemctl --user is-active --quiet event-gradients; do sleep 30; done
MJ_CHUNKS=3 MJ_WARM=1 .venv/bin/python -m artifacts.experiments.20261126_frame_read.memory_job > $E/memory_job_smoke.log 2>&1 || { echo "smoke failed" >> $E/memory_job.log; exit 1; }
.venv/bin/python -m artifacts.experiments.20261126_frame_read.memory_job > $E/memory_job.log 2>&1; echo "exit $?" >> $E/memory_job.log
