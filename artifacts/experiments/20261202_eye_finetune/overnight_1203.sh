#!/bin/bash
# CUDA-graph benchmark, then the eye fine-tune queue (each logs to its own folder).
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m artifacts.experiments.20261202_interactive_dream.graphs > artifacts/experiments/20261202_interactive_dream/run/graphs.log 2>&1
echo "graphs exit $?" >> artifacts/experiments/20261202_interactive_dream/run/graphs.log
exec /bin/bash artifacts/experiments/20261202_eye_finetune/run.sh
