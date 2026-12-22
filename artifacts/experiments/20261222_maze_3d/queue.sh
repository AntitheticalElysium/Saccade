#!/usr/bin/bash
# After AP1.5: its S1 and memory readings, then AP1 on the mazes with a decision at its first checkpoint.
# A failed AP1.5 reading is reported and does not block the maze run (the two are separate worlds). Everything the maze run itself
# depends on holds: the corpus whole, the judge working, and the decision (recall.py, verdict). To release a hold: touch $MZ/GO
# Never edit this file while its service runs: Bash reads a script as it goes. Stop the service, edit, start it again.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=$PWD/.venv/bin/python ARM=$PWD/artifacts/experiments/20261222_maze_3d AP=$PWD/artifacts/saccade_ap15/p1_world1 MZ=$PWD/artifacts/saccade_ap1_maze/p1_world1
FIRST=2500 SECOND=5000                                                   # updates of checkpoints 1 and 2 (1,024 frames each)
say() { echo "$(date '+%d %b %H:%M') $*"; }
alive() { case "$(systemctl --user show -p ActiveState --value $1)" in active|activating|deactivating) true;; *) false;; esac; }   # a restart counts
arm() { PYTHONPATH=$ARM $PY -P -u "$@"; }
hold() { say "HOLD: $* (release: touch $MZ/GO)"; rm -f $MZ/GO; until [ -e $MZ/GO ]; do sleep 20; done; rm -f $MZ/GO; say "released"; }
mkdir -p $MZ

while alive saccade-ap15; do sleep 30; done
grep -q '"checkpoint": 10,.*"monitor"' $AP/log.jsonl || { say "FAILED: AP1.5 did not reach its last checkpoint. Nothing else starts"; exit 1; }
say "AP1.5 complete. S1 starts"
if $PY -u -m saccade.eval.after_p1 --completed $AP 1 > $AP/s1_launch.log 2>&1 && [ -s $AP/s1/results.json ]; then say "S1 done"; else say "FAILED: S1 (s1_launch.log, s1/eval.log)"; fi
CK=$($PY -c "import json;print(json.load(open('$AP/s1/selection.json'))['checkpoint_path'])" 2>/dev/null) || { CK=$AP/ckpt_10.pt; say "WARNING: S1 selected no checkpoint; the memory reading uses the last one"; }
mkdir -p $AP/s1
if $PY -u -m saccade.eval.memory $CK $AP/s1/memory.json > $AP/memory.log 2>&1; then say "memory over several lives done"; else say "FAILED: memory over several lives (memory.log)"; fi

while alive maze-corpus || alive maze-corpus-share6; do sleep 30; done
until arm $ARM/convert.py; do hold "the maze corpus is not whole"; done
until arm $ARM/miniature.py > $MZ/miniature.log 2>&1; do hold "the miniature run fails (miniature.log)"; done
until arm $ARM/recall.py --rehearse > $MZ/rehearsal.log 2>&1; do hold "the judge fails on an untrained model (rehearsal.log)"; done

run() { for i in 1 2 3; do arm -m saccade.train p1 1 --out $MZ "$@" >> $MZ/train.out 2>&1 && return 0; say "maze trainer stopped (attempt $i), resuming"; sleep 30; done; return 1; }
judge() {                                                                # $1 checkpoint; prints gain, harm, unclear or failed
  if arm $ARM/recall.py $MZ/ckpt_$1.pt $MZ/recall_$1.json > $MZ/recall_$1.log 2>&1; then $PY -c "import json;print(json.load(open('$MZ/recall_$1.json')).get('verdict','failed'))"; else echo failed; fi; }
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
