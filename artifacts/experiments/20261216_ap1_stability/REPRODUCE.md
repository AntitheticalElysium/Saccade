# How to reproduce the follow-up

Take the repo with AP1 world 1, S1 samples, S0 labels, the episode archives and the preceding investigations. [Plan](PLAN.md) · [Sources](SOURCES.md) · [Earlier inputs](../20261216_ap1_integration/verified.json). No changes to saccade, no actor training and no FINAL. The scripts import the earlier experiment's exact Mamba CPU reference in isolated processes. Run the GPU monitor and independent multi-draw replication as separate processes, as shown, so they use native Mamba and no CPU override. Intermediate arrays are resumable by completed batch. Use a fresh scratch directory before changing weights or seeds.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
study=artifacts.experiments.20261216_ap1_stability
run_ap1_cpu() {
    count="$1"
    entry="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$count" MKL_NUM_THREADS="$count" nice -n 14 .venv/bin/python -B -u -m "$study.$entry" "$@"
}
run_ap1_gpu() {
    entry="$1"
    shift
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 .venv/bin/python -B -u -m "$study.$entry" "$@"
}
run_ap1_cpu 1 simulator
run_ap1_cpu 1 creatures
run_ap1_cpu 1 matched
run_ap1_cpu 1 observed
run_ap1_cpu 1 dynamics
run_ap1_cpu 1 unsupported
run_ap1_cpu 1 sampling
run_ap1_cpu 2 branches 2
run_ap1_cpu 1 rank
run_ap1_cpu 1 returns
run_ap1_cpu 1 horizons
run_ap1_cpu 1 grounding
run_ap1_cpu 1 lifetime
run_ap1_cpu 1 older_stats
run_ap1_cpu 1 support
run_ap1_cpu 2 starting
run_ap1_cpu 2 credit_memory
run_ap1_cpu 2 crossover
run_ap1_cpu 2 crossover --negative
run_ap1_cpu 1 memory_chart
run_ap1_cpu 2 teacher
run_ap1_cpu 1 align
run_ap1_gpu replicate
run_ap1_cpu 1 fit
run_ap1_cpu 1 readout
run_ap1_cpu 1 gradients
run_ap1_cpu 1 sensitivity
run_ap1_cpu 1 scale_check
run_ap1_cpu 1 dev 0
run_ap1_cpu 1 dev 1
run_ap1_gpu sweep
run_ap1_cpu 1 sweep_stats
run_ap1_gpu monitor candidate published
run_ap1_gpu capture_check
run_ap1_gpu capture_check --flags
run_ap1_gpu monitor fixed_13519 new_13519 scale_13519
run_ap1_cpu 1 gate fixed_13519 published
run_ap1_cpu 1 gate new_13519 published
run_ap1_cpu 1 gate scale_13519 published
run_ap1_cpu 1 gate new_13519 fixed_13519
run_ap1_cpu 1 gate scale_13519 fixed_13519
run_ap1_cpu 1 gate candidate published
run_ap1_gpu multi
run_ap1_cpu 1 rank --multi
run_ap1_cpu 1 returns --multi
run_ap1_cpu 1 horizons --multi
run_ap1_gpu multi --older
run_ap1_cpu 1 older_stats --imagined
run_ap1_cpu 1 figure
```

The long CPU studies can run independently after the simulator. To reduce elapsed time, the optional packets module computes the end of the teaching series with the same per-batch seed. The optional --reverse argument to branches 2 fills final paired batches. The default forward workers skip those files. The optional dev workers 2 and 3 likewise complete the ends of the two DEV partitions. Never share scratch files with other experiments.

## Interpretive constraints

- The previous [CPU controls](../20261216_ap1_integration/RESULTS.md) supply the first factual-plan CPU draw, in 24 exact batches. The new first-command branch recomputes the belief with the counterfactual command. Its physical history, place store, record and previous looks do not change. The draw key depends only on batch, time and trial. First-step movements, sampled rewards and termination and expected reward agree between read arms. The full plan never enters the world as a suggestion. Each step receives its command causally.
- Game intervention roles are fixed before any prediction. The original simulator random sequence must reproduce the full positions, creature masks in view, health, rewards and endings. The 64 alternative keys under the recorded plan must reproduce the previous engine experiment. Only independent keys enter the return targets. A branch ceases to accrue after its terminal reward. There is no terminal value tail. Argmax ties across plans split evenly. Two-plan regret is measured against the larger of two mean simulator payoffs. Margins estimated on 64 draws may be noisy, especially near zero. The split-half simulator control reports the residual noise.
- Occupancy is estimated by the exact checkpoint-bound S1 classifier. The accuracy on true frames bounds observer limitations in this domain only. It cannot certify calibration on generated features. Some analyses use probability mass in addition to the classifier mode. No label enters motion prediction, gaze or branch generation. Visibility and ground labels used only for selecting panels, offline matching, and scoring.
- Teaching replay matches the original history of training looks back to 31 steps or the last episode boundary. The first packet requires 8 prior frames. Zero-padding at earlier steps is masked and the recurrent carry resets on episode start. The intervening snapshots are frozen teacher approximations. This method does not reproduce AP1's 10,000 original final eye updates and continuous joint world training. The controller itself is never resumed, truncated or modified. Optimizer draws are repeated measurements of one frozen world.
- Unless explicitly identified as the release procedure, intervals are paired game bootstrap estimates from 2,000 resamples. The release code uses 4,000 resamples and one-sided 95% lower bounds. When directly comparing heads the same uniform baseline cancels. Exploratory analyses use repeated observations of the same world. Multiple comparisons are uncorrected.

Additional quarter-rate evaluation, after inspecting the stability controls

```sh
run_ap1_cpu 1 dev 0 --slow
run_ap1_cpu 1 dev 1 --slow
run_ap1_cpu 1 dev_stats
run_ap1_gpu monitor slow_13519
run_ap1_cpu 1 gate slow_13519 published
run_ap1_cpu 1 gate slow_13519 fixed_13519
run_ap1_cpu 1 precision
run_ap1_cpu 1 verify
```

The initial standalone eye check failed its comparison against the training log. Its mismatches are recorded in EYE.md. The corrected monitor matches all five means and lower bounds. The graph diagnostic uses 96 windows in its capture comparison and 32 windows in its flag comparison. Each has two draws. Only the full monitor uses 720 windows and six draws. One partial older-history worker and two CPU DEV workers exited with status 143 without a Python exception. They resumed from completed atomic batches. The run directory is excluded from Git. All paired scores refer to completed batches. Claim-relevant arrays for replay, rollouts, controls and qualifications are retained in paired.npz.

## Paired data conventions

In paired.npz the first axis of branch, multi and older arrays is the same 192 games. Read the branch arrays for the two CPU draws, multi for the eight GPU draws and older for the first two GPU draws with earlier carry. The sequence fields are game × draw × plan × read condition × step, in recorded/altered and intact/prior order. The values fields are reduced over steps. The paired reward arrays under cross and failed use episode × query × intervention × statistic. Queries are stone and furnace. The five interventions are intact, remove stone reward, remove furnace reward, erase stone command and erase furnace command. Statistics are probability of a reward ≥ .5 and expected reward. Query metadata is episode, earlier stone and furnace action times and the two later action times (zero based). Monitor fields are sums and denominators per game for bootstrapping. The DEV fields average the two shared tapes.

Development notes. The first GPU teacher invocation constructed rotary features across devices and stopped before recording any dense examples. Moving the look head setup before device transfer fixed it. A one-game subgroup had no confidence interval, so the report printer skips that interval. The first reward check assumed every achievement led to a net reward ≥ .5. One simultaneous seven-health hit disproved that assumption. The final check reconstructs each reward exactly and uses the threshold only for the large-reward proxy. All reported comparisons use complete panels.
