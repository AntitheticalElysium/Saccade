#!/bin/bash
# Hand off only after the live, resumable 500-update unit finishes on the same GPU.
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run/full"
exec >> "$here/run/full/train.log" 2>&1
parent="$here/run/world/ckpt_52.pt"
echo "Full continuation armed $(date '+%F %T'); waiting for the live 500-update shadow block"
while true; do
    service=$(systemctl --user show saccade-ap1p4-ft.service -p ActiveState --value)
    case "$service" in
        active|activating|reloading|deactivating) sleep 15 ;;
        inactive)
            if [[ ! -s "$parent" ]]; then
                echo "The shadow unit ended without ckpt_52.pt. Run stopped at the handoff."
                exit 2
            fi
            break ;;
        *) echo "The shadow unit is in state '$service'. Run stopped at the handoff."; exit 2 ;;
    esac
done
exec 9> "$here/run/gpu.lock"
flock -n 9
(( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 ))
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Starting full continuation $(date '+%F %T')" >> "$here/run/full/starts"
exec "$repo/.venv/bin/python" -u -m artifacts.experiments.20261207_ap1p4_finetune.continue_full "$parent" "$here/run/full"
