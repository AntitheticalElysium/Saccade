# Reproduction and data

Base b464aec0. Plan c3b09a9b preceded this run. This is a frozen DEV diagnostic. No weight files were changed, and nothing generated is committed to factual history. Scripts outside the experiment are imported from that base. All generated state and temporary caches are local under `run/` and excluded from Git.

## Portable audit

```sh
cd artifacts/experiments/20261217_phase1_evidence
OPENBLAS_NUM_THREADS=1 ../../../.venv/bin/python -B verify.py
```

The verifier requires NumPy, `paired.npz`, `donors.npz` and the reported JSON. It recomputes donor counts, mass totals, hit and intrusion rates from individual draws, paired estimates and both interval levels. The sufficient statistics do not independently validate the simulator, checkpoint or representation. `cells.csv` is the changed-cell table. `second=0` identifies the original cohort and `second=1` the disjoint-game secondary cohort. Each row holds the previous distinct terrain, target, reader outputs on the sensed input and original or replayed samples, and mean outcomes over the 32 fresh draws.

## Full run

Use the checked-out environment and its local support-v2 data, S0 DEV labels, world 1 checkpoint 10, the saved 192 simulator roots and the [learned-blend run](../20261217_learned_place_read/RESULTS.md). The latter needs its coefficients, `run/s1/results.samples.npz`, terrain reader and `run/witnessed_returns.csv`. Preserve the original group order, pose calibration and RNG indexing. The CUDA scripts require the trained model and Mamba. Reproduce in a clean directory, as checkpointed stages reuse completed groups. These commands can run in order. The recorded campaign streamed groups to later stages as they became available.

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/ap1-rover-plots
study=artifacts.experiments.20261217_phase1_evidence
p1_cpu() {
    module="$1"
    shift
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -u -m "$study.$module" "$@"
}
p1_gpu() {
    module="$1"
    shift
    MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -B -u -m "$study.$module" "$@"
}
p1_cpu panel
p1_gpu capture --test
p1_gpu capture
p1_cpu separate
p1_cpu refit
p1_gpu draw --test
p1_gpu draw
p1_cpu effects
p1_cpu diagnose
p1_cpu checks
p1_cpu split
p1_cpu audit
p1_cpu package
p1_cpu figure
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B artifacts/experiments/20261217_phase1_evidence/verify.py
```

## Checks and implementation details

- `panel.py` verifies the original SHA-256, 310 pairs of sample and slot IDs, control order, 256 original and 126 prior hits, restores the supplementary S1 rows and reconstructs the order of rows within the complete CUDA random batch. This is necessary because S1 interleaves a different-on-return census and schedules additional engine requests. The AP1 evaluation wrapper runs in smoke mode only to obtain the original published head with its saved scaling, without invoking an unrelated resume check. The actual panels, context, original gaze and sampling are reconstructed explicitly.
- `capture.py` re-encodes observations from reset in the original 512-frame blocks using the saved gaze tape. Replays have real S1 temporal keys, denoising noise, delayed writes, a carried four-store state and the learned blend. Each treatment sees the same pre-query state. End padding is never used for a scored intervention. The longest groups take most time. A first logging attempt scattered bf16 weights into fp32 buffers. It failed before publishing a group. The final instrumentation repeats the same weight calculation in the read's fp32 scope.
- `separate.py` uses only already eligible frames when constructing replacement values. An early call omitted a parameters argument and stopped before writing a treatment. `refit.py` directly reconstructs the four counterfactuals from source keys, observations and strengths in float64. Refit checks are independent of the carried precision and output matrices and use the same identification of the eligible observations.
- `draw.py` executes the entire physical section of the native sampler. The frame's fine crop cannot change the current physical predictions, so no later sharp rendering is required. The first smoke broadcast a precomputed belief projection with a different GEMM shape from the native sampler and failed tight equality. The final smoke uses a batch-matched projection, contiguous inputs and equal padding. It compares the physical and full samplers and checks order and repeat controls. BF16 arithmetic across different launch shapes and floating reductions can still differ from the original saved S1 sample. We report the original replay and packed-noise agreement separately. The main results use the 32 matched fresh draws. The 33rd uses the old S1 noise and is excluded from the main analysis.
- An initial grading pass encountered a duplicate name for two different age and noise statistics. The final code keeps them separate. The offline audit initially tried to read prior draws past index 4,095. Those draws exist on the original control panel only. The final prior comparison is restricted to that panel.
- Each fresh draw has independent periphery and lighting noise, repeated across arms at a site. Sites in the same game at the same time get the same random tape. The sensory and generated representations use the existing frozen S1 terrain reader. Soft probabilities quantify the probe, without assuming calibration on hallucinated latents. MSE uses the actual current AP1 periphery token as target. Mean accuracy elsewhere excludes the treated cell. Neutralizing the entire read, the previous record or the temporal cache changes many inputs, so these are stress tests.
- All arms use identical real pasts. Old and fresh interventions change a value at a single physical output slot, through all four stored channels and eight injections. They leave the other query slots, including lighting, alone. Later denoiser processing can propagate the effect spatially. The altered write is never supplied as a fresh sensory observation to the agent.
- Percentile intervals resample episodes within a panel, carrying the entire set of sites and their paired draws. Repeated sites retain their original weighting. Main comparisons use 10,000 draws. A, B and AB have 98⅓% pointwise intervals for the three-test Bonferroni family on the original panel. Supplemental intervals are pointwise. Descriptive conditional panels and mechanisms use 4,000 or 5,000 resamples where indicated by the code. Neither seed replication nor the secondary panel constitutes a second trained world.

## Array keys

The optional subgroup code compares poses at the last clear sighting and at the query for familiar-versus-shifted. The separate `moved` field indicates a difference between the poses at t and t − 5. `delay` is the gap since the last clear sighting, and the dark flag uses light below 0.5.

F = learned read. A = remove old-only viewpoints. B = correct old contributions at mixed viewpoints. AB = both. `table` = direct weighted observations with the same candidate weights, bypassing ridge. Its A, B and AB variants preserve the same edits. `clear` = direct clear post-change observations only, with write weighting within pose and the surviving original attention re-normalized across poses. `latest_pose` = existing regression at the latest eligible donor. `latest_table` = the revised direct table at that donor. `latest` = last *clear* eligible projected write. `last_raw` = latest geometrically present eligible projected write, including occlusion. `stale` = preceding clear, distinct write, or first clear observation on an unchanged control. `neutral` = current slot's empty prior. `whole_empty` = all query slots from the prior. `fresh_ridge` = factual regression restricted to poses with clear updated evidence. `old_ridge` = factual regression restricted to poses with clear earlier evidence, possibly including mixed poses. `strongest` = donor of maximum factual blend weight. `zero_record`, `no_recent`, `remove_record_and_recent` remove S4D, temporal context or both on the current call. The matching `clear_*` controls use the clean direct evidence. `repeat` is an unchanged copy.
