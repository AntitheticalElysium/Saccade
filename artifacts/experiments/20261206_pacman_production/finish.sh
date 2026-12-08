#!/usr/bin/env bash
set -euo pipefail

folder=artifacts/experiments/20261206_pacman_production
module=artifacts.experiments.20261206_pacman_production
run="$folder/run"
store=artifacts/pacman_support_v4
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python=(.venv/bin/python -u)
exec 9>"$run/finish.lock"
flock -n 9

game=/home/antithetical/.cache/saccade-pacman/game
test "$(git -C "$game" rev-parse HEAD)" = 7407174c1d6a38be8cd230577489e39e0873145b
test -z "$(git -C "$game" status --porcelain --untracked-files=no)"

heldout_only=${1:-}
printf '%s collecting held-out cohorts\n' "$(date -Is)"
for split in monitor dev final; do
    case "$split" in monitor) n=32 ;; dev) n=100 ;; final) n=120 ;; esac
    "${python[@]}" -m "$module.jobs" "$split" "$n"
    bash "$folder/workers.sh" detail "$run/${split}_jobs.jsonl" "$run/$split" 2
    if [[ "$split" != monitor ]]; then
        "${python[@]}" -m "$module.fork_jobs" "$split" --split "$split" --attempts 7 --name "${split}_fork_jobs"
        bash "$folder/workers.sh" fork "$run/${split}_fork_jobs.jsonl" "$run/${split}_verified" 2
    fi
    "${python[@]}" -m "$module.holdout" "$split"
    "${python[@]}" -m "$module.encode_plan" "$split" --selection "${split}_selected" --name "$split" --split "$split"
done
if [[ "$heldout_only" == --heldout-only ]]; then exit 0; fi

# Render only after the fixed TRAIN selection and seed-1 loader exposure pass.
"${python[@]}" -c 'import json, sys; r=json.load(open(sys.argv[1])); assert r["pass"] and r["validation_scale"] == 1' "$run/training_audit.json"

cat "$run/"{train,monitor,dev,final}_render.jsonl > "$run/all_render.part"
mv "$run/all_render.part" "$run/all_render.jsonl"
printf '%s rendering selected trajectories\n' "$(date -Is)"
"${python[@]}" -m "$module.reuse_assets"
bash "$folder/workers.sh" render "$run/all_render.jsonl" "$run/complete_assets" 5
printf '%s packing and verifying the Saccade store\n' "$(date -Is)"
"${python[@]}" -m "$module.pack" "$run/"{train,monitor,dev,final}_episodes.jsonl \
    --assets 'complete_assets_[0-9].jsonl' --audit "$run/training_audit.json" --store "$store"
"${python[@]}" -m "$module.compare"
printf '%s complete\n' "$(date -Is)"
