#!/bin/bash
# December's motor needs its own motor.py (commit e85fcfc5: the later one gives each token a view of its own), its world's package and its own helpers.
cd "$(dirname "$0")/../../.." || exit 1
E=$PWD/artifacts/experiments O=~/.cache/saccade_runs/20261229_motor_diagnosis
mkdir -p "$O/first"
for f in motor train; do git show e85fcfc5:artifacts/experiments/20261224_maze_motor/$f.py > "$O/first/$f.py"; done
FIRST=$O/first; [ -d "$O/$MOTOR/code" ] && [ -n "$MOTOR" ] && FIRST=$O/$MOTOR/code                 # (a motor with code of its own: 20261229_eight_commands)
exec systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 env MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH="$FIRST:$E/20261224_maze_motor:$E/20261222_maze_3d:$E/20261229_motor_diagnosis" .venv/bin/python -P "$E/20261229_motor_diagnosis/steer.py" "$@"
