#!/bin/bash
# December's code (commit e85fcfc5) with this folder's motor in the place of its own; its world's package; the same limits as in December.
#   systemd-run --user --unit=saccade-eight-commands -p MemoryMax=12G -p MemorySwapMax=0 systemd-inhibit --what=idle:sleep --why="The eight-command test of the maze motor" bash "$PWD/run.sh" train
#   ./run.sh test
# Its games and answers are read as any motor's: MOTOR=eight_commands ../20261229_motor_diagnosis/run.sh ...
cd "$(dirname "$0")/../../.." || exit 1
E=$PWD/artifacts/experiments O=~/.cache/saccade_runs/20261229_motor_diagnosis/eight_commands
mkdir -p "$O/code"
git show e85fcfc5:artifacts/experiments/20261224_maze_motor/motor.py > "$O/code/december.py"
git show e85fcfc5:artifacts/experiments/20261224_maze_motor/train.py > "$O/code/train.py"
cp "$E/20261229_eight_commands/motor.py" "$O/code/motor.py"
export MAMBA_DETERMINISTIC=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$O/code:$E/20261224_maze_motor:$E/20261222_maze_3d:$E/20261229_eight_commands:$E/20261229_motor_diagnosis"
case $1 in
    train) exec .venv/bin/python -P "$E/20261229_eight_commands/ahead.py" "${@:2}" >> "$O/run.log" 2>&1 ;;
    test) exec .venv/bin/python -P "$E/20261229_eight_commands/test_ahead.py" ;;
esac
