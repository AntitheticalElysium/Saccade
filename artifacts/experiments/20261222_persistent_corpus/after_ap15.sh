#!/usr/bin/bash
# After AP1.5: its S1 and its memory readings. Nothing else starts (the user, 22 December: the maze arm is designed and tested first).
cd /home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA || exit 1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=$PWD/.venv/bin/python AP=$PWD/artifacts/saccade_ap15/p1_world1
say() { echo "$(date '+%d %b %H:%M') $*"; }
alive() { case "$(systemctl --user show -p ActiveState --value $1)" in active|activating|deactivating) true;; *) false;; esac; }   # a restart counts

while alive saccade-ap15; do sleep 30; done
grep -q '"checkpoint": 10,.*"monitor"' $AP/log.jsonl || { say "FAILED: AP1.5 did not reach its last checkpoint. Nothing else starts"; exit 1; }
say "AP1.5 complete. S1 starts"
if $PY -u -m saccade.eval.after_p1 --completed $AP 1 > $AP/s1_launch.log 2>&1 && [ -s $AP/s1/results.json ]; then say "S1 done"; else say "FAILED: S1 (s1_launch.log, s1/eval.log)"; fi
CK=$($PY -c "import json;print(json.load(open('$AP/s1/selection.json'))['checkpoint_path'])" 2>/dev/null) || { CK=$AP/ckpt_10.pt; say "WARNING: S1 selected no checkpoint; the memory reading uses the last one"; }
mkdir -p $AP/s1
if $PY -u -m saccade.eval.memory $CK $AP/s1/memory.json > $AP/memory.log 2>&1; then say "memory over several lives done"; else say "FAILED: memory over several lives (memory.log)"; fi
say "readings done. The GPU is free"
