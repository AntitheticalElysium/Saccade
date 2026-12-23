#!/usr/bin/bash
# The maze pilot (the user, 23 December): AP1 on the mazes to its FIRST checkpoint, every reading of it, and stop. Nothing here can continue the
# run: a full one needs the user's word and a script of its own. Its checkpoint is exact, so the full run would go on from it.
# Started by hand: systemd-run --user --unit=maze-pilot bash pilot.sh [check]        # check: every step but the training, on an untrained network
# Never edit this file while its unit runs: Bash reads a script as it goes.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
E=$PWD/artifacts/experiments PY=$PWD/.venv/bin/python; A=$E/20261222_maze_3d J=$E/20261223_maze_judge O=$E/20261223_maze_object_test
RUN=$HOME/.cache/saccade_runs PANEL=$HOME/.cache/saccade_runs/20261223_maze_judge/panel MZ=$PWD/artifacts/saccade_ap1_maze/p1_world1 FIRST=2500     # updates: 2.56 M frames
say() { echo "$(date '+%d %b %H:%M') $*"; }
arm() { PYTHONPATH=$A $PY -P -u "$@"; }
stop() { say "STOPPED: $*"; exit 1; }

$PY $J/freeze.py check || stop "the judge isn't the frozen one"
arm $A/convert.py || stop "the corpus is not whole"
if [ "$1" = check ]; then R=$RUN/20261222_maze_3d/check NAME=check CK=$R/untrained.pt; rm -rf $R; mkdir -p $R
  arm $A/untrained.py $CK || stop "no untrained network"
else R=$MZ/readings_01 NAME=pilot01 CK=$MZ/ckpt_01.pt; mkdir -p $R
  [ -e $CK ] || { say "training to the first checkpoint"; arm -m saccade.train p1 1 --out $MZ --updates $FIRST >> $MZ/train.out 2>&1 || stop "the trainer (train.out)"; }
  [ -s $CK ] || stop "no first checkpoint"
fi
say "readings of $CK"
for panel in dev turns; do
  { arm $A/answers.py $CK $PANEL/$panel.npz $R/answers_$panel.npz && $PY $J/judge.py $PANEL/$panel.npz $R/answers_$panel.npz $R/judge_$panel.json; } > $R/judge_$panel.log 2>&1 && say "judged: $panel" || say "FAILED: the judge on $panel (judge_$panel.log)"
done
arm $A/eye_test.py $CK $R/eye.json > $R/eye.log 2>&1 && say "read: is there anything for the eye to learn" || say "FAILED: the eye's test (eye.log)"
arm $A/in_use.py $CK $R/in_use.json > $R/in_use.txt 2>&1 && say "read: which parts are in use" || say "FAILED: the parts in use (in_use.txt)"
PYTHONPATH=$A $PY -P $O/codes.py $CK $NAME > $R/codes.log 2>&1 || say "FAILED: the stored codes (codes.log)"
for s in percept key value0 value1 value2 value3 value; do (cd $O && CUDA_VISIBLE_DEVICES= $PY probe.py $NAME/$s 0); done > $R/objects.txt 2>&1; say "read: the hidden objects"
$PY $A/summary.py $R | tee $R/summary.txt
say "the pilot is over. Nothing follows"
