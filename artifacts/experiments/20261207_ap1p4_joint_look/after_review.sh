#!/usr/bin/env bash
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
review="$here/run/look"
out="$here/run/look_scheduled"
mkdir -p "$here/run"
exec >> "$here/run/look_scheduled.log" 2>&1

unit=saccade-ap1p4-joint-look-review.service
echo "Waiting for the exact review stop from $unit at $(date '+%F %T')"
while true; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in
        active|activating|reloading|deactivating) sleep 15 ;;
        inactive)
            if [[ ! -s "$review/through_1500.json" ]]; then
                echo "The review service exited without its completed receipt." >&2
                exit 2
            fi
            break ;;
        *) echo "The review service ended in state '$state'." >&2; exit 2 ;;
    esac
done

exec 9>> "$here/../20261207_ap1p4_finetune/run/gpu.lock"
flock -w 120 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ! "$used" =~ ^[0-9]+$ ]] || (( used > 1350 )); then
    echo "GPU is busy or unavailable ($used MiB)." >&2
    exit 2
fi
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$repo" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ ! -s "$here/run/review_resume_check.txt" ]]; then
    # The trainer restores the source at exactly its completed cutoff, so it takes zero updates.
    before=$(sha256sum "$review/latest.pt")
    "$repo/.venv/bin/python" -u -m artifacts.experiments.20261207_ap1p4_joint_look.train \
        --eye look --budget 5000 --through 1500 --out "$review"
    after=$(sha256sum "$review/latest.pt")
    [[ "$before" == "$after" ]] || { echo "The review checkpoint changed during restore." >&2; exit 2; }
    printf '%s\n' "$after" > "$here/run/review_resume_check.partial"
    mv -- "$here/run/review_resume_check.partial" "$here/run/review_resume_check.txt"
fi
echo "Launching scheduled continuation at $(date '+%F %T')"
exec "$repo/.venv/bin/python" -u -m artifacts.experiments.20261207_ap1p4_joint_look.scheduled_continue "$review" "$out"
