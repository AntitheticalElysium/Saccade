#!/bin/bash
# run.sh craftax|maze PROGRAM ARGS: each world's agent has its own version of the saccade package
cd "$(dirname "$0")"; R=$PWD/../../..
[ "$1" = craftax ] && export PYTHONPATH=$R:$PWD || export PYTHONPATH=$PWD/../20261222_maze_3d:$PWD
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JAX_PLATFORMS=cpu
W=$1; P=$2; shift 2
exec $R/.venv/bin/python -P $P $W "$@"
