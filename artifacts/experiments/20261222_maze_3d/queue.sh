#!/usr/bin/bash
# After AP1.5: its S1 and memory readings, then AP1 on the mazes with the recall reading at its first checkpoint and at the end.
# Every step leaves its own output; a failed reading never blocks the maze run, a failed AP1.5 does.
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=$PWD/.venv/bin/python ARM=$PWD/artifacts/experiments/20261222_maze_3d AP=$PWD/artifacts/saccade_ap15/p1_world1 MZ=$PWD/artifacts/saccade_ap1_maze/p1_world1
say() { echo "$(date '+%d %b %H:%M') $*"; }
alive() { case "$(systemctl --user show -p ActiveState --value $1)" in active|activating|deactivating) true;; *) false;; esac; }   # a restart counts
while alive saccade-ap15; do sleep 30; done
grep -q '"checkpoint": 10,.*"monitor"' $AP/log.jsonl || { say "AP1.5 did not reach its last checkpoint: nothing else starts"; exit 1; }
say "AP1.5 complete; S1"
$PY -u -m saccade.eval.after_p1 --completed $AP 1 > $AP/s1_launch.log 2>&1; say "S1 exit $?"
CK=$($PY -c "import json;print(json.load(open('$AP/s1/selection.json'))['checkpoint_path'])" 2>/dev/null || echo $AP/ckpt_10.pt)
$PY -u -m saccade.eval.memory $CK $AP/s1/memory.json > $AP/memory.log 2>&1; say "memory over several lives exit $?"
mkdir -p $MZ
while alive maze-corpus; do sleep 30; done
PYTHONPATH=$ARM $PY -P $ARM/convert.py || { say "conversion failed"; exit 1; }
say "maze AP1 to its first checkpoint"
run() { for i in 1 2 3; do PYTHONPATH=$ARM $PY -P -u -m saccade.train p1 1 --out $MZ "$@" >> $MZ/train.out 2>&1 && return 0; say "maze trainer exit $?, resuming"; sleep 30; done; return 1; }
run --updates 2501 || exit 1
PYTHONPATH=$ARM $PY -P -u $ARM/recall.py $MZ/ckpt_01.pt $MZ/recall_01.json > $MZ/recall_01.log 2>&1; say "recall at checkpoint 1 exit $?"
run || exit 1
PYTHONPATH=$ARM $PY -P -u $ARM/recall.py $MZ/ckpt_10.pt $MZ/recall_10.json > $MZ/recall_10.log 2>&1; say "recall at checkpoint 10 exit $?"
