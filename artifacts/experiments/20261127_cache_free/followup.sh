#!/usr/bin/env bash
set -euo pipefail
pkg=artifacts.experiments.20261127_cache_free
run=artifacts/experiments/20261127_cache_free/run
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH="$PWD"
py=.venv/bin/python

case "${1:-world}" in
    world)
        if [[ ! -s "$run/long_mid.npz" ]]; then
            "$py" -m "$pkg.audit" c long_mid --weights "$run/long_c/c_120.pt" --only-intact
        fi
        if [[ ! -s "$run/long_final.npz" ]]; then
            "$py" -m "$pkg.audit" c long_final --weights "$run/long_c/latest.pt" --only-intact
        fi
        "$py" -m "$pkg.audit" c budget_long4 --weights "$run/long_c/latest.pt" --reserve 4
        "$py" -m "$pkg.audit" c budget_cold4 --reserve 4
        "$py" -m "$pkg.audit" c budget_120_4 --weights "$run/latest.pt" --reserve 4
        "$py" -m "$pkg.audit" c budget_long2 --weights "$run/long_c/latest.pt" --reserve 2
        "$py" -m "$pkg.audit" c budget_long0 --weights "$run/long_c/latest.pt" --reserve 0
        "$py" -m "$pkg.audit" c budget_learned0 --weights "$run/long_c/latest.pt" --reserve 0 --rank learned
        "$py" -m "$pkg.summarize_budgets"
        "$py" -m "$pkg.dream" c long_dream --weights "$run/long_c/latest.pt"
        "$py" -m "$pkg.compare_long"
        ;;
    cost)
        mkdir -p "$run/scratch"
        export TMPDIR="$PWD/$run/scratch"
        for steps in 64 256; do
            for arm in c memory native; do
                "$py" -m "$pkg.bench_cost" updates "$arm" --steps "$steps" --repeats 3
            done
        done
        for arm in c memory; do
            "$py" -m "$pkg.bench_cost" stream "$arm" --repeats 30
        done
        ;;
    *) exit 2 ;;
esac
