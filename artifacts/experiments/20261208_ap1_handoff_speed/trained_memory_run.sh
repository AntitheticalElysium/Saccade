#!/usr/bin/env bash
set -euo pipefail
module=artifacts.experiments.20261208_ap1_handoff_speed.trained_memory
output=artifacts/experiments/20261208_ap1_handoff_speed/run/trained_memory
mkdir -p "$output"
run() {
    local tag="$1"
    shift
    echo "starting $tag" >&2
    taskset -c 2-5 .venv/bin/python -u -m "$module" "$@" > "$output/$tag.log" 2>&1
    echo "finished $tag" >&2
}
if [[ ! -s "$output/initial/native_evaluation.npz" ]]; then run init evaluate initial; fi
for arm in native fast; do
    if [[ ! -s "$output/$arm/weights.pt" ]]; then run "train_$arm" train "$arm"; fi
    if [[ ! -s "$output/$arm/native_evaluation.npz" ]]; then run "eval_$arm" evaluate "$arm"; fi
done
if [[ ! -s "$output/fast/fast_evaluation.npz" ]]; then run cross evaluate fast --fast-evaluation; fi
run report report
for arm in initial native fast; do
    if [[ ! -s "$output/$arm/native_evaluation_acquired100.npz" ]]; then
        run "acquired_$arm" evaluate "$arm" --learned-gaze
    fi
done
run report100 report --learned-gaze
for arm in native fast; do
    if [[ ! -s "$output/$arm/native_evaluation_own100.npz" ]]; then
        run "own_$arm" evaluate "$arm" --learned-gaze --own-gaze
    fi
done
run reportown report --own-gaze
