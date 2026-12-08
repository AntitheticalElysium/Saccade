#!/usr/bin/env bash
set -euo pipefail
export PACMAN_TOOLS=/home/antithetical/.cache/saccade-pacman/tools
folder=artifacts/experiments/20261206_pacman_production
# Chromium's Unix socket address has a fixed byte limit. Keep its temporary
# profiles under a short private path, while bulk data stays in the workspace.
export TMPDIR="/tmp/pc4-$(id -u)"
mkdir -m 700 -p "$TMPDIR"
base=artifacts/experiments/20261203_pacman_world/generator/worker.js
audit=artifacts/experiments/20261206_pacman_census/replay.js
mode=$1
input=$2
prefix=$3
lanes=$4
pids=()
for ((i=0;i<lanes;i++)); do
    (
      for trial in 1 2 3; do
        if nice -n 12 node "$folder/engine.js" /home/antithetical/.cache/saccade-pacman/game "$base" "$audit" "$input" "${prefix}_$i.jsonl" "$i" "$lanes" "$mode"; then
          exit 0
        fi
        printf 'Worker %s failed on attempt %s; preserving completed outputs.\n' "$i" "$trial"
        if ((trial<3)); then sleep 12; fi
      done
      exit 1
    ) >> "${prefix}_$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
