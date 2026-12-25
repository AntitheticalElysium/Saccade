# Reproduction and evidence boundaries

Use checkout 5a093f05 plus this experiment. All scripts are isolated in this folder. The simulator imports [Claude's law implementation](../20261217_persistent_world_laws/laws.py) and the existing support-v2 PPO checkpoint. No changes are made to those modules. The generated action traces in `run/*.npz` are local caches. The two per-world tables and the compact restart branches are included for independent arithmetic checks.

## Quick check

From the repository root, run `OPENBLAS_NUM_THREADS=1 .venv/bin/python -B artifacts/experiments/20261217_memory_design_review/verify.py`. Only NumPy and the saved results are needed. This verifies the aggregate counts, paired differences, branch calculations and benchmark summaries. It cannot validate the underlying simulator.

## Complete run

Use the project environment, the installed Craftax Classic package, the original expert weights, local S0 labels and the previous [delayed intervention](../20261217_active_recollection/REPRODUCE.md) caches. Full CUDA timing needs AP1 world 1 checkpoint 10, S1 histories, DEV data and the learned read coefficients. Run the following commands from the repository root. Use a clean experiment directory to regenerate the raw arrays. Reuse of a completed array is enabled for collection. The seed keys in the file names are arm indices. Keep the same backend and original batch sizes.

```sh
export JAX_PLATFORMS=cpu MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
study=artifacts.experiments.20261217_memory_design_review
review_cpu() {
    module="$1"
    shift
    CUDA_VISIBLE_DEVICES="" taskset -c 0,2,4,6,8,10 nice -n 9 .venv/bin/python -B -u -m "$study.$module" "$@"
}
review_cpu base
review_cpu reproduce
review_cpu simulate --test
review_cpu simulate
review_cpu simulate --origin
review_cpu land --test
review_cpu land
review_cpu simulate --yields
review_cpu schedule
review_cpu support
review_cpu audit
review_cpu compare
review_cpu contrasts
taskset -c 0,2,4,6,8,10 nice -n 9 .venv/bin/python -B -u -m "$study.cost" --quiet-run
review_cpu verify
```

In the recorded campaign the initial simulator, upstream replay, and landscape work overlapped on separate CPU workers. CPU times depend strongly on contention. The main GPU comparison was repeated after the heavy CPU work finished. The earlier concurrent pass is retained in `run/timing_checkpointed.json`. The original non-checkpointed diagnostic hit the allocator cap. The saved successful results use activation checkpointing. The 68% device allocation fraction was retained. The denoiser timing loop never calls an optimizer.

## Interpretation and checks

- `sim_i_b_c` holds the submitted reset geometry, with law indicator b and transient reset indicator c. `origin_i_b_1` also excludes the dead player as a spawn obstacle. `yield_i_1_1` uses this corrected implementation with just the three varied yields. The unused placement self-check was removed from the output after it was found to test the player as an obstacle. No statistic depends on that field.
- Exposure after a life boundary includes the respawn observation by convention. Coverage reports the case excluding it separately. The baseline uses a geometric screen footprint without a visibility classifier. Counts of the special yield opportunities exclude terminal events and require a distinct previous site, not a distinct creature identity. Law identity, exact sensory state, positions and intervention labels are confined to these measurements.
- The per-world pools are stratified by the four noise probabilities. Equal player panels are used for raw counts. Transition-weighted estimates apply the actual earlier TRAIN time shares. `contrasts.py` uses 5,000 paired world resamples within each stratum. The restart test uses 5,000 paired resamples, single-group comparisons use 4,000, and `support.py` uses 4,000 paired episode resamples. Percentile intervals are pointwise and the resource-only arm is exploratory.
- `schedule.py` uses the project solver with synthetic key sequences. `cost.py` uses precomputed actual history inputs and frozen place reads. CUDA event times are for the specified forward or forward/backward pass only. The asynchronous sampler, Mamba, cost of reading and writing memory, conditional branches and release guard have no measured whole-system time in this investigation. A complete parity check needs the new agent and reset semantics.
- The first, second and later observations under each intervention may diverge because the same policy reacts to different histories. Paired common randomness is not a claim that the behavior remained fixed.
