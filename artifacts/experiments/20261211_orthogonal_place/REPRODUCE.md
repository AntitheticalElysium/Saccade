# Reproducing the experiment

Run from the repository root with its pinned Python environment and the existing Craftax corpus, sensor labels and trained four-store checkpoints. The ordinary continuations fork `artifacts/experiments/20261208_ap1_handoff_speed/run/trained_memory/native/weights.pt`. Its SHA-256 is `531e35f75b9df602d11bd0eca0621807f42abb5ebe4c7710fc8a12d714f9b5ed`. The alternate frozen comparison reads `seed2/native/weights.pt` under the same directory. No slow weights or corpus shards are redistributed with these results.

```sh
pkg=artifacts.experiments.20261211_orthogonal_place
py=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$py -m "$pkg.bank_checks"
$py -m "$pkg.live_check" --device cpu
$py -m "$pkg.diagnostic"
$py -m "$pkg.interference"
$py -m "$pkg.native_damage"
$py -m "$pkg.peak_control"
$py -m "$pkg.random_controls"
$py -m "$pkg.retained"
$py -m "$pkg.causality"
$py -m "$pkg.structured_bench" --device cpu
$py -m "$pkg.exposure"
$py -m "$pkg.address_stress"
```

The supplied panel manifest fixes episode identities, lengths and membership. To rebuild it, run `panels` and then `alternate --plan`. Trainer and evaluator guard completed outputs. Use a separate experiment checkout or output directory to repeat the measurements independently.

```sh
for seed in 73034 94673; do
    for mode in ridge orthogonal mub_min balanced_min; do
        $py -m "$pkg.train_arm" "$mode" "$seed"
        for panel in replicate load ordinary changes; do
            $py -m "$pkg.evaluate" "$mode" "$seed" "$panel"
        done
        $py -m "$pkg.evaluate" "$mode" "$seed" replicate --drift
    done
    for mode in ridge orthogonal mub_min; do
        $py -m "$pkg.dreams" "$mode" "$seed"
    done
done

for mode in ridge orthogonal mub haar balanced aliased root mub_min balanced_min mub_task balanced_task learned_ridge mub_ridge flipped_ridge haar_ridge balanced_ridge root_ridge; do
    $py -m "$pkg.evaluate" "$mode" 0 replicate
done
for mode in ridge orthogonal mub_min balanced_min; do
    $py -m "$pkg.evaluate" "$mode" 0 load
done
for seed in 73034 94673; do
    $py -m "$pkg.evaluate" orthogonal "$seed" replicate --weights-mode ridge
    $py -m "$pkg.evaluate" ridge "$seed" replicate --weights-mode orthogonal
done
$py -m "$pkg.alternate"
$py -m "$pkg.parity"
$py -m "$pkg.live_check" --device cuda
$py -m "$pkg.live_cost"
$py -m "$pkg.structured_bench" --device cuda
$py -m "$pkg.search_parity"
$py -m "$pkg.fast_live_check"
$py -m "$pkg.report"
$py -m "$pkg.contrasts"
$py -m "$pkg.tails"
$py -m "$pkg.dream_report"
$py -m "$pkg.make_results"
```

The raw paired receipts and aggregate tables are included. Each NPZ contains numerical evaluation results, episode positions within the panel and scoring masks expressed as counts. Its companion JSON records episode IDs and factual head losses. The rollout files keep every draw and horizon per root. For a quick independent high-load pixel check, sum `0.10 * intact0_rgb_archive + 0.55 * intact4_rgb_archive` over the rows matching `regular` in each file, form the candidate/ridge ratio, subtract one and multiply by 100. Reuse the same episode indices on both arms for each bootstrap draw. Revisit scene selection happens before either model is evaluated.

To rebuild the two-page PDF, run `make_brief.py` with a Python environment providing ReportLab and the system DejaVu fonts. The canonical CPU and CUDA test suite is `.venv/bin/python -m pytest saccade/tests -q`.
