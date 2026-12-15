#!/usr/bin/env bash
# From the project root. The four bounded continuations and calibrations must already be complete.
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MAMBA_DETERMINISTIC=1 LOC_DEVICE=cpu JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run=artifacts/experiments/20261214_spatial_motion/run
pkg=artifacts.experiments.20261214_spatial_motion
for seed in 73034 94673; do
    for arm in native spatial; do
        test -f "$run/${seed}_${arm}/done.json"
    done
done

time_case() {
    local what="$1" seed="$2" arm="$3"
    echo "$(date +%T) $what $seed $arm"
    .venv/bin/python -u -m "$pkg.timing" "$what" "$seed" "$arm" >> "$run/${what}_${seed}_${arm}.log" 2>&1
}

case "${1:-all}" in
    clocks|all)
        for arm in plain native spatial; do time_case bench 73034 "$arm"; done
        for arm in spatial native plain; do time_case bench 94673 "$arm"; done
        time_case checkpoint 73034 spatial
        time_case checkpoint 73034 native
        .venv/bin/python -m "$pkg.cost"
    ;;
esac
case "${1:-all}" in
    panels|all)
        # These two processes own disjoint results. Both are capped at 2 GiB. No timing measurements overlap.
        for seed in 73034 94673; do
            test -f "$run/${seed}_native/calibrated_ridge_${seed}.pt"
        done
        for stage in final adapt; do
            if test "$stage" = final; then
                args=(screen ordinary load replicate)
            else
                args=(adapt)
            fi
            echo "$(date +%T) $stage"
            .venv/bin/python -u -m "$pkg.dreams" 73034 "${args[@]}" >> "$run/${stage}_73034.log" 2>&1 &
            first=$!
            .venv/bin/python -u -m "$pkg.dreams" 94673 "${args[@]}" >> "$run/${stage}_94673.log" 2>&1 &
            second=$!
            failures=0
            wait "$first" || failures=$((failures+1))
            wait "$second" || failures=$((failures+1))
            test "$failures" -eq 0
            if test "$stage" = final; then .venv/bin/python -m "$pkg.stats"; fi
        done
    ;;
esac
echo "$(date +%T) done"
