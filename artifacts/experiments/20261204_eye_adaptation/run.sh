#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../.."
mkdir -p "$here/run"
exec 9>"$here/run/gpu.lock"
flock -n 9
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base=artifacts.experiments.20261204_eye_adaptation
guard() {
    local used available
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    (( used < 1000 && available > 6291456 ))
}
if [[ ${1:-} == evaluate ]]; then
    shift
    for arm in "$@"; do
        guard
        .venv/bin/python -m "$base.evaluate" "$arm" > "$here/run/eval_$arm.log" 2>&1
    done
    exit
fi
if (( $# == 0 )); then
    set -- learned chooser center
fi
for arm in "$@"; do
    guard
    .venv/bin/python -m "$base.train" "$arm" --smoke > "$here/run/smoke_$arm.log" 2>&1
done
if [[ $# == 3 ]]; then
    .venv/bin/python - "$here/run" <<'PY'
import json
from pathlib import Path
import sys
p=Path(sys.argv[1])
arms=("learned","chooser","center")
tapes=[[json.loads(line)["tape"] for line in (p/f"smoke_{a}/train.jsonl").read_text().splitlines()] for a in arms]
assert len(tapes[0])==2 and tapes[0]==tapes[1]==tapes[2]
print("Matched reset smoke and identical physical tapes in all arms.",flush=True)
PY
fi
for arm in "$@"; do
    guard
    .venv/bin/python -m "$base.train" "$arm" > "$here/run/train_$arm.log" 2>&1
done
