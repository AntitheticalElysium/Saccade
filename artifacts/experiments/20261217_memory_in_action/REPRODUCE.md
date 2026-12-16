# Recreate the memory-in-action investigation

Use the repository at ad1c52de plus this directory. The released AP1 system is unchanged. Use the project environment and run from the repository root. No FINAL episodes are read. The code paths to recompute the experiments require the local training and DEV archives, geometry calibration, AP1 world 1 checkpoint 10, the S1 reader and gaze history, and the previous work's cached tapes. See the [earlier choice experiment](../20261216_prospective_choice/REPRODUCE.md) and [AW1 acquisition](../20261216_aw1_readouts/REPRODUCE.md). Preserve their split order. Recreate missing prerequisite files in isolated scratch space first. The root for this experiment's caches is `run/` beside this file. Complete blocks and fitted weights are reused. Keep outputs from a different checkpoint, code version or dataset separate.

## Invocation

The sequence below is serial for a laptop. During the original investigation independent jobs shared time and were resource limited. Use the same CPU or CUDA backend where specified. Exact training floats are not portable. Host and device checks refer to the initial run only. Leave headroom for both the file cache and the GPU driver. JAX is used on the CPU for the simulator.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_PLATFORMS=cpu
export MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=/tmp/ap1-rover-plots
study=artifacts.experiments.20261217_memory_in_action
memory_cpu() {
    count="$1"
    module="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS="$count" OMP_NUM_THREADS="$count" nice -n 10 .venv/bin/python -B -u -m "$study.$module" "$@"
}
memory_cuda() {
    module="$1"
    shift
    MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -B -u -m "$study.$module" "$@"
}

# Shared sensory histories and experimental timeline. Acquisition requires CUDA.
memory_cuda capture check
memory_cuda capture all
memory_cpu 1 dataset valid train dev
memory_cpu 1 motor targets
memory_cpu 2 offers valid5 valid7 train5 dev5 dev7

# Reference plans, transfer to disjoint plans and two causal address checks.
memory_cuda sweep train old
memory_cpu 1 sweep select old
memory_cuda sweep test old
memory_cpu 1 grades old
memory_cpu 2 motion
memory_cpu 2 localize
memory_cpu 1 trace
memory_cpu 1 compression
memory_cpu 2 compression --grade
memory_cpu 2 freshness

# Witness quality versus reading, with a model learned from sensory error.
memory_cpu 1 placement --select
memory_cuda placement --smoke
memory_cuda placement
memory_cpu 2 placement_scores
memory_cpu 1 lineage
memory_cpu 2 temporal
memory_cpu 1 rerank
memory_cpu 1 feedback
memory_cuda placement --temporal
memory_cpu 1 rerank --score
memory_cuda placement --rolling --smoke
memory_cuda placement --rolling
memory_cpu 1 feedback --score rolling
memory_cpu 1 figures

# Earlier paid outcomes for the same command, updated on the factual gaze history.
memory_cpu 2 ledger
memory_cpu 1 binding --select
memory_cpu 4 binding --smoke
memory_cpu 4 binding
memory_cpu 2 specificity
memory_cpu 1 identity

# Unconstrained imitation and real play.
memory_cuda motor fit
memory_cpu 1 motor lock
memory_cuda motor eval
memory_cpu 1 grades motor
memory_cuda play --parity
memory_cuda play --check
memory_cuda play

# Proposals sampled from a frozen perceptual imitation head.
memory_cpu 2 free collect validp validq trainp devp devq
memory_cuda free fit
memory_cuda free test
memory_cpu 1 consult
memory_cuda independence
memory_cuda strong
memory_cpu 3 natural

# The predeclared bound in free.json failed. The extra receding-horizon trial was skipped.
```

## Interfaces and scope

- `core.py` imports the original S1 evaluation and the preceding study. `capture.py` reconstructs learned spatial coordinates and materializes the exact eligible prefix with the native store solve. `independence.py` reruns the future-edit test on the same validation games after fitting. The conditional training and sensory comparisons use aligned support. Exposure times are in real observation steps.
- `dataset.py` is the row map. The options table contains the previous eight-route decision indices including extra historical sites. The actor table uses a random phase of the every-third-step sample. `offers.py` associates a *new* offer index with the underlying decision index. `dev7_plans.index`, for example, is required to look up the options-table entry for a long plan. The evaluation program checks these distinctions.
- `readers.py` supplies a neural attention field over 145 calibrated locations, including a learned null. `sweep.py` scores motion and reward on hypothetical actions without writing. `selection_old.json` records the within-seed best epoch by centered MSE, then the between-architecture calibration choice by mean ordinary validation reward. `grades.py` reports per-seed choices averaged after the decision. The historical field called `rmse` stores centered **mean squared** error, without taking a square root. `strong.py` uses the same detached transport for the additional checks. `natural.py` omits the centered loss entirely since it trains only from the trajectory actually experienced. No simulator forks are used to fit that arm.
- `motion.py` changes how the query moves. `localize.py` changes only the final query or deletes one retrieval token. `trace.py` requires a successful last displacement on every tape for its conservative contact test and keeps a case study. The looser analysis uses the last requested heading, which need not be observed when no movement occurs.
- `freshness.py` uses labels only to measure what can be decoded. `placement.py` replays equal real histories. `lineage.py` reconstructs the canonical phase-selected viewpoint. `temporal.py` learns the temporal and spatial coefficients and checks analytic gradients. `rerank.py` requires exact matching addresses and slots to reuse an answer, then checks the control for every recomputed group. `feedback.py` precomputes the same causal score and replays it at every time, including changes to future memory writes. The prefix check truncates each replay and demands identical earlier choices. This is an evaluator convenience, not a deployable index.
- `ledger.py` replays achieved-event flags as evaluation instrumentation. `binding.py` changes a single previous scalar in the belief input. `specificity.py` substitutes only the resulting corrected belief in a fixed choice scorer. `identity.py` examines the difference between those activations. CPU Mamba uses the earlier local inference reference. Do not use its measurements as a claim of exact equality to GPU computation.
- `motor.py` trains eight outputs with a separate expert mask on each. `play.py` evaluates on real observations from physical reset. Each trial samples its own observations under the learned eye following the common seed fixation. Only the action likelihoods or proposed sequence scores come from the new models. `free.py` generates unconstrained command proposals and trains on their simulator outcomes. The experiment distinguishes average performance across fits in the choice tests from ensembling the fits in live control.
- All intervals in the reports unless otherwise stated use the S1 episode-clustered bootstrap with 2,000 draws, resampling numerator and denominator together. These describe variation across games conditional on the trained system and simulator samples. No adjustment for many exploratory comparisons. Respect the difference between a held-out comparison within this experiment and an untouched final test.

## Supplementary diagnostics

Run these commands after the above. The GPU version of the reward check uses independent scratch files and a different batching order. Agreement is measured on matched cases.

```sh
memory_cuda binding --gpu --smoke
memory_cuda binding --gpu
memory_cpu 2 specificity --native
memory_cpu 1 readout
memory_cpu 2 reach
memory_cpu 2 sequence --train
memory_cpu 2 sequence --branch
memory_cpu 2 sequence --report
memory_cpu 1 starting
memory_cuda motor fit sight:aux
memory_cuda motor eval sight:aux
memory_cuda play --match
memory_cpu 1 autonomy
memory_cuda play --cross
memory_cuda play --replicate
memory_cpu 1 factorial
memory_cpu 1 ordinary
memory_cuda placement --ordinary --smoke
memory_cuda placement --ordinary
memory_cpu 1 ordinary --report
memory_cpu 3 correlation
memory_cpu 3 remove
memory_cuda play --replicate --prefix
memory_cuda play --ablate
memory_cpu 1 intervention
memory_cpu 1 export
.venv/bin/python artifacts/experiments/20261217_memory_in_action/verify.py
```

The command sequence generator uses a frozen behavior head (seed 7731) and teacher-forced earlier actions **only** in the conditional likelihood. During branch generation it receives its own proposals. The seven-command test repeats the same random numbers as the independent proposal bank. Identical first commands and their first rewards are checked exactly. A distinct ordering control preserves every per-horizon count at each state.

`autonomy.py` reports unique positions including the start. The raw policy script's separate `explored` field counts positions reached after movement only. The published mean returns include the transition into death and no later rewards. Environment resets are real held-out reset keys, with fresh subsequent keys. Ended lanes in a vectorized batch are excluded permanently after the first terminal reward. Do not treat a 256-command truncation as lifetime performance.

`verify.py` uses only the included compact action choices, executed values and readouts. It recomputes the contrasts under a separate NumPy calculation of each clustered interval. This validates the summaries, not the correctness of the simulator or representation acquisition by itself.

The additional cross-evaluation after training on one experienced continuation is `memory_cpu 3 correlation`, run after both `natural` and all three `sequence` commands. The script loads the three existing seeds and the exact branch tables. The eligibility gate for re-planning refers to the original branch-trained pair. It is unchanged after this secondary finding.

## Run notes

The first version of the specificity report indexed the offer axis where the step axis was intended. It stopped on a shape mismatch before producing a result. The successful version takes the last time of each of eight offers separately. The long same-command result was reproduced independently on the GPU. In the final live intervention, a loop variable in the new test driver initially replaced the input field name and stopped on the missing store key before saving a group. The rerun uses distinct variable names and asserts the field identity. No partial intervention trajectories were reused. The four original policy comparisons and independent early replication did not execute that conditional branch.

Experimental caches and all fitted parameters remain in the ignored directory, about 20 GB for the full study. The committed subset contains the measured tables, figures, sources, procedures and compressed audit data. Only NumPy is required to recheck the paired numbers from the committed files.
