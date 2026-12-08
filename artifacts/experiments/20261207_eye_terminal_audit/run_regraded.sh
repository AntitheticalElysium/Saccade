#!/bin/bash
# Hand off at the verified, atomic 1,500-update save. Never touch the parent files.
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
run="$repo/artifacts/experiments/20261207_ap1p4_finetune/run"
source_run="$run/full"
output="$run/regraded"
unit=saccade-ap1p4-ft-full.service
mkdir -p "$output/tmp"
exec >> "$output/train.log" 2>&1
exec 8> "$output/handoff.lock"
flock -n 8
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$output/tmp"
python="$repo/.venv/bin/python"
target="$source_run/ckpt_28.pt"
latest="$source_run/latest.pt"
if [[ ! -s "$output/latest.pt" ]]; then
    echo "Regraded handoff armed $(date '+%F %T'); waiting for the 1,500-update checkpoint"
    until [[ -s "$target" && -s "$latest" && ! "$latest" -ot "$target" ]]; do
        state=$(systemctl --user show "$unit" -p ActiveState --value)
        case "$state" in
            active|activating|reloading|deactivating) sleep 3 ;;
            *) echo "Checkpoint unavailable and source unit is $state"; exit 2 ;;
        esac
    done
    if [[ -e "$source_run/ckpt_29.pt" ]]; then
        echo "The source has advanced past the authorized handoff checkpoint"
        exit 2
    fi
    "$python" -c 'import sys, zipfile
for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise SystemExit(f"Invalid checkpoint data: {path}")' "$target" "$latest"
    systemctl --user stop "$unit"
    echo "Source stopped after durable checkpoint $(date '+%F %T')" >> "$output/starts"
fi
exec 9> "$run/gpu.lock"
flock -n 9
(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 ))
exec "$python" -u -m artifacts.experiments.20261207_eye_terminal_audit.resume_regraded --old-run "$source_run" --out "$output"
