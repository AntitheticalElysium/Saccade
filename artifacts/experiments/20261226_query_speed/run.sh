#!/usr/bin/env bash
# bash run.sh cpu|gpu maze|craftax SCRIPT [ARGS]. Uses the checkout's existing environment.
set -eu
f="$(cd "$(dirname "$0")" && pwd)"
cd "$f/../../.."
export SPEED_WORLD="$2" MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
if [[ $1 = gpu ]]; then
    # Refuse to compete. This wrapper never schedules a job.
    state=$(systemctl --user show saccade-asking.service -p ActiveState --value)
    if [[ "$state" != inactive ]]; then echo "saccade-asking service: $state"; exit 90; fi
    # On this driver, nvidia-smi includes two display clients in its compute list.
    # Keep those clients alive and leave headroom. Refuse any other job.
    clients=$(nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader,nounits)
    if [[ -n "$clients" ]]; then
        printf '%s\n' "$clients" | awk -F', ' '
            $2 ~ /^[0-9]+$/ && $2 <= 192 && ($3=="swaync" || $3 ~ /^\/usr\/share\/code\/code --type=gpu-process /) {next}
            {print "GPU busy, pid " $1; exit 91}'
    fi
    [[ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -1)" -ge 4950 ]] || exit 92
    export CUDA_VISIBLE_DEVICES=0
else
    [[ $1 = cpu ]] && export CUDA_VISIBLE_DEVICES='' || exit 93
fi
script="$3"; shift 3
mkdir -p "$f/run"
exec .venv/bin/python -u "$f/$script" "$@"
