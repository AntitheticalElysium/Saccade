#!/usr/bin/env bash
set -euo pipefail
pkg=artifacts.experiments.20261127_cache_free
out=artifacts/experiments/20261127_cache_free/run
export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH="$PWD"
py=.venv/bin/python

case "${1:-audit}" in
    audit)
        "$py" -m "$pkg.audit" c u604_r0_k8 --weights "$out/unreserved/c_196.pt" --reserve 0 --frames 8
        "$py" -m "$pkg.audit" c u800_r0_k8 --weights "$out/unreserved/latest.pt" --reserve 0 --frames 8
        "$py" -m "$pkg.audit" c u800_r4_k8 --weights "$out/unreserved/latest.pt" --reserve 4 --frames 8
        for k in 6 4; do
            "$py" -m "$pkg.audit" c "u800_r0_k$k" --weights "$out/unreserved/latest.pt" --reserve 0 --frames "$k"
            "$py" -m "$pkg.audit" c "u408_r0_k$k" --weights "$out/long_c/latest.pt" --reserve 0 --frames "$k"
        done
        "$py" -m "$pkg.summarize_unreserved"
        ;;
    dream)
        "$py" -m "$pkg.dream" c u408_dream --weights "$out/long_c/latest.pt" --reserve 0 --full-overlay
        "$py" -m "$pkg.dream" c u800_dream --weights "$out/unreserved/latest.pt" --reserve 0 --full-overlay
        "$py" -m "$pkg.summarize_unreserved"
        ;;
    cost)
        mkdir -p "$out/scratch"
        export TMPDIR="$PWD/$out/scratch"
        "$py" -m "$pkg.bench_cost" budget_sweep c --reserve 0 --repeats 3
        "$py" -m "$pkg.summarize_unreserved"
        ;;
    control)
        # Matched control (Claude, 11-27): the same 392 updates from C-408 on unreserved's stream, 4 guaranteed of 8.
        "$py" -m "$pkg.cache_free" --focus reserved_control --resume "$out/long_c/latest.pt" --reserve 4 --frames 8 --updates 392 --cap 1100
        "$py" -m "$pkg.audit" c ctl800_r4_k8 --weights "$out/reserved_control/latest.pt" --reserve 4 --frames 8
        "$py" -m "$pkg.audit" c ctl800_r0_k8 --weights "$out/reserved_control/latest.pt" --reserve 0 --frames 8
        ;;
    budget2)
        # Smaller budgets that keep the latest two frames, so the budget effect isn't the withheld latest frame.
        for k in 6 4; do
            "$py" -m "$pkg.audit" c "u408_r2_k$k" --weights "$out/long_c/latest.pt" --reserve 2 --frames "$k"
            "$py" -m "$pkg.audit" c "u800_r2_k$k" --weights "$out/unreserved/latest.pt" --reserve 2 --frames "$k"
            "$py" -m "$pkg.audit" c "ctl800_r2_k$k" --weights "$out/reserved_control/latest.pt" --reserve 2 --frames "$k"
        done
        "$py" -m "$pkg.summarize_unreserved"
        ;;
    *) exit 2 ;;
esac
