#!/bin/bash
# The control training: December's train.py and motor.py (commit e85fcfc5), its world's package, its helpers, the same limits as in December.
#   systemd-run --user --unit=saccade-watch-only -p MemoryMax=12G -p MemorySwapMax=0 systemd-inhibit --what=idle:sleep --why="A control training of the maze motor" bash "$PWD/watch.sh"
cd "$(dirname "$0")/../../.." || exit 1
E=$PWD/artifacts/experiments O=~/.cache/saccade_runs/20261229_motor_diagnosis
mkdir -p "$O/first" "$O/watch_only"
for f in motor train; do git show e85fcfc5:artifacts/experiments/20261224_maze_motor/$f.py > "$O/first/$f.py"; done
exec env MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$O/first:$E/20261224_maze_motor:$E/20261222_maze_3d" \
    .venv/bin/python -P "$E/20261229_motor_diagnosis/watch_only.py" "$@" >> "$O/watch_only/run.log" 2>&1
