#!/usr/bin/env bash
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"

case "${1:-}" in
    review) through=1500 ;;
    finish) through="${3:-5000}" ;;
    *) echo "Usage: bash run.sh review|finish [look|window] [5000|6000]" >&2; exit 2 ;;
esac
eye="${2:-look}"
budget="${3:-5000}"
[[ "$eye" == look || "$eye" == window ]] || exit 2
[[ "$budget" == 5000 || "$budget" == 6000 ]] || exit 2
out="$here/run/$eye"
mkdir -p "$out"
# Share the previous Pac-Man arm's GPU lock. A live demo is reported, never stopped.
exec 9>> "$here/../20261207_ap1p4_finetune/run/gpu.lock"
flock -n 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ! "$used" =~ ^[0-9]+$ ]] || (( used > 1350 )); then
    echo "GPU is busy or unavailable ($used MiB). The run did not start." >&2
    exit 2
fi
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$repo" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date '+%F %T') $eye through $through of $budget" >> "$out/starts"
exec "$repo/.venv/bin/python" -u -m artifacts.experiments.20261207_ap1p4_joint_look.train \
    --eye "$eye" --budget "$budget" --through "$through" --out "$out" >> "$out/train.log" 2>&1
