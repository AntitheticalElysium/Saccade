#!/bin/bash
# run.sh craftax|maze PROGRAM|-m MODULE [ARGS ...]      each world's agent has its own version of the saccade package.
#   checks on the finished agents (fields.py, eye_need.py, recency.py): their own packages, with the world's name as first argument
#   arm/WORLD, if build.py has made it, comes first for everything else (NEW=1)
cd "$(dirname "$0")"; E=$PWD/.. R=$PWD/../../..
[ "$1" = craftax ] && S=$R || S=$E/20261222_maze_3d
[ -n "$NEW" ] && S=$PWD/arm/$1
export PYTHONPATH=$S:$PWD:$E/20261225_one_recall:$E/20261225_recall_panel
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JAX_PLATFORMS=cpu
W=$1; shift
if [ "$1" = -m ] || [ -n "$NEW" ]; then exec $R/.venv/bin/python -P "$@"; else P=$1; shift; exec $R/.venv/bin/python -P "$P" "$W" "$@"; fi
