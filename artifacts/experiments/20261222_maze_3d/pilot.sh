#!/usr/bin/bash
# AP1 on the mazes. Without a word: to its FIRST checkpoint, every reading of it, and stop (the pilot, done 23 December: a gain, RESULTS.md).
# full: on from the exact checkpoint to the end, the same readings of the last one, and stop (the user, 23 December, after the pilot's gain).
# check: every step but the training, on an untrained network.
# Started by hand: systemd-run --user --unit=maze-full bash pilot.sh full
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
elif [ "$1" = full ]; then R=$MZ/readings_10 NAME=maze10 CK=$MZ/ckpt_10.pt; mkdir -p $R
  [ -s $MZ/ckpt_01.pt ] && [ -s $MZ/latest.pt ] || stop "no first checkpoint to go on from"
  for try in 1 2 3; do                                       # a crash goes on from the last checkpoint, which is exact
    [ -s $CK ] && break
    say "training to the end (start $try)"; arm -m saccade.train p1 1 --out $MZ >> $MZ/train.out 2>&1 || say "the trainer stopped (train.out)"
  done
  [ -s $CK ] || stop "no last checkpoint"
elif [ -n "$1" ]; then stop "check, full, or nothing"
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
say "over. Nothing follows"
