#!/usr/bin/env bash
set -euo pipefail

module=artifacts.experiments.20261208_ap1_handoff_speed.trained_memory_replication
folder=artifacts/experiments/20261208_ap1_handoff_speed/run/trained_memory/seed2
mkdir -p "$folder"
for arm in native fast; do
    if [[ ! -s "$folder/$arm/weights.pt" ]]; then
        taskset -c 2-5 .venv/bin/python -u -m "$module" train "$arm" > "$folder/train_$arm.log" 2>&1
    fi
    if [[ ! -s "$folder/$arm/native_evaluation_acquired100.npz" ]]; then
        taskset -c 2-5 .venv/bin/python -u -m "$module" evaluate "$arm" > "$folder/eval_$arm.log" 2>&1
    fi
done
taskset -c 2-5 .venv/bin/python -u -m "$module" report > "$folder/report.log"
