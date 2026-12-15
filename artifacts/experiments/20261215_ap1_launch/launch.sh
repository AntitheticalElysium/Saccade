#!/usr/bin/env bash
# AP1 world SEED (default 1): python -m saccade.train p1 SEED under systemd, from initialisation or resuming its
# latest.pt (AGENT.md decision 3 item 7). Restart on failure resumes from the recovery point or the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SEED=${1:-1}
UNIT=saccade-ap1-world${SEED}
systemctl --user is-active --quiet "$UNIT" && { echo "$UNIT is already running"; exit 1; }
nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1>500{busy=1} END{exit !busy}' \
  && { echo "GPU busy"; exit 1; }
git diff --quiet HEAD -- saccade || { echo "saccade/ has uncommitted changes: commit before a run"; exit 1; }
systemd-run --user --unit="$UNIT" --same-dir -p MemoryMax=16G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=5 -p StartLimitIntervalSec=12h \
  -E MAMBA_DETERMINISTIC=1 -E JAX_PLATFORMS=cpu -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E OMP_NUM_THREADS=4 \
  .venv/bin/python -u -m saccade.train p1 "$SEED"
echo "launched $UNIT at $(git rev-parse --short HEAD); attach S1 with install_s1_hook.py $SEED"
