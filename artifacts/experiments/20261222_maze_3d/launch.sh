#!/usr/bin/bash
# AP1 on the mazes, started by hand once the arm's design is settled and tested (the user, 22 December). Everything it depends on holds: the
# corpus whole, a miniature run, the frozen judge readable, and its decision at the first checkpoint (answers.py, then judge.py; the user agreed
# the rule: gain goes on, unclear is read again at the second checkpoint, anything else waits). To release a hold: touch $MZ/GO
# Never edit this file while its service runs: Bash reads a script as it goes. Stop the service, edit, start it again.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=$PWD/.venv/bin/python ARM=$PWD/artifacts/experiments/20261222_maze_3d MZ=$PWD/artifacts/saccade_ap1_maze/p1_world1
FIRST=2500 SECOND=5000                                                   # updates of checkpoints 1 and 2 (1,024 frames each)
say() { echo "$(date '+%d %b %H:%M') $*"; }
arm() { PYTHONPATH=$ARM $PY -P -u "$@"; }
hold() { say "HOLD: $* (release: touch $MZ/GO)"; rm -f $MZ/GO; until [ -e $MZ/GO ]; do sleep 20; done; rm -f $MZ/GO; say "released"; }
mkdir -p $MZ

J=$PWD/artifacts/experiments/20261223_maze_judge PANEL=~/.cache/saccade_runs/20261223_maze_judge/panel/dev.npz
until $PY $J/freeze.py check; do hold "the judge isn't the frozen one"; done
until arm $ARM/convert.py; do hold "the maze corpus is not whole"; done
until arm $ARM/miniature.py > $MZ/miniature.log 2>&1; do hold "the miniature run fails (miniature.log)"; done
until arm $ARM/answers.py --rehearse $PANEL > $MZ/rehearsal.log 2>&1; do hold "an untrained model cannot answer the judge (rehearsal.log)"; done

run() { for i in 1 2 3; do arm -m saccade.train p1 1 --out $MZ "$@" >> $MZ/train.out 2>&1 && return 0; say "maze trainer stopped (attempt $i), resuming"; sleep 30; done; return 1; }
judge() {                                                                # $1 checkpoint; prints gain, harm, unclear or failed
  if arm $ARM/answers.py $MZ/ckpt_$1.pt $PANEL $MZ/answers_$1.npz > $MZ/judge_$1.log 2>&1 && $PY $J/judge.py $PANEL $MZ/answers_$1.npz $MZ/judge_$1.json >> $MZ/judge_$1.log 2>&1
  then $PY -c "import json;print(json.load(open('$MZ/judge_$1.json'))['recall']['verdict'])"; else echo failed; fi; }
say "maze AP1 starts"
run --updates $FIRST || { say "FAILED: the maze trainer"; exit 1; }
V=$(judge 01); say "decision at checkpoint 1: $V"
case $V in
  gain) ;;
  unclear) run --updates $SECOND || { say "FAILED: the maze trainer"; exit 1; }
           V=$(judge 02); say "decision at checkpoint 2: $V"
           [ "$V" = gain ] || hold "after a second reading, the memory's gain is: $V";;
  *) hold "the first reading says: $V";;
esac
run || { say "FAILED: the maze trainer"; exit 1; }
say "maze AP1 complete. Final reading: $(judge 10)"
