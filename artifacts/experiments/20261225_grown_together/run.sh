#!/bin/bash
# run.sh craftax|maze PROGRAM [ARGS ...]      each world's agent has its own version of the saccade package; the pasts come from ../20261225_recall_panel/gather.py
cd "$(dirname "$0")"; E=$PWD/.. R=$PWD/../../..
[ "$1" = craftax ] && S=$R || S=$E/20261222_maze_3d
export PYTHONPATH=$S:$PWD:$E/20261225_one_recall:$E/20261225_recall_panel
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JAX_PLATFORMS=cpu
exec $R/.venv/bin/python -P "$2" "$1" "${@:3}"
