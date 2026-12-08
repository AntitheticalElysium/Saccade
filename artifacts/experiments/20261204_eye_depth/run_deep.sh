#!/usr/bin/env bash
set -euo pipefail

out=artifacts/experiments/20261204_eye_depth/run
package=artifacts.experiments.20261204_eye_depth
exec 9>artifacts/experiments/20261204_eye_runtime/run/gpu.lock
flock -w 1200 9
exec >"$out/deep.log" 2>&1
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
(( used < 1000 )) || { printf 'GPU used %s MiB\n' "$used"; exit 1; }
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for split in train val dev; do .venv/bin/python -u -m "$package.depth" "$split" --deep; done
CUDA_VISIBLE_DEVICES= LOC_DEVICE=cpu .venv/bin/python -u -m "$package.depth" fit --deep
for arm in d5_empty d6_empty d7_empty d8_empty; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    (( used < 1000 )) || { printf 'GPU used %s MiB\n' "$used"; exit 1; }
    .venv/bin/python -u -m "$package.timing" "$arm" --label "${arm}_prefill" --prefill >"$out/timing_${arm}_prefill.log" 2>&1 || printf '%s timing failed\n' "$arm"
done
best=$(.venv/bin/python - <<'PY'
import importlib,json
m=importlib.import_module("artifacts.experiments.20261204_eye_depth.tables")
r=m.timing()
bases=[s["seconds"] for k,s in r.items() if k in ("base","base_repeat")]
if not bases:
    raise SystemExit(0)
threshold=1.20*min(bases)
vals=json.loads((m.OUT/"fit_deep.json").read_text())
valid=[k for k in vals if k+"_prefill" in r and r[k+"_prefill"]["seconds"]<=threshold]
if valid:
    print(min(valid,key=lambda k:vals[k]["validation_mse"]))
PY
)
printf 'Deeper finalist: %s\n' "${best:-none}"
if [[ -n "$best" ]]; then
    .venv/bin/python -u -m "$package.parity" --arm "$best"
    for split in natural event; do .venv/bin/python -u -m "$package.evaluate" "$split" --deep "$best"; done
fi
