# Association factorial · methods and reproduction

[Protocol b06f9b5c](PLAN.md) preceded the fresh evaluation worlds. [Fit specification 63faa6e9](LOCK.md) preceded optimization. [Scoring refinement ebcd82ab](SCORING.md) fixed details with partial training logs available but before scoring any fitted network on the test stimuli. [Post hoc checks faaad5d0](LOCALIZE.md) are separate. Source checkout 52a0f67e. The installed canonical Saccade recipe was read only.

## What is a trial?

We use genuine rendered Classic observations with the measured travel direction. A is a 7 by 3 patch at the trailing edge and B the leading patch. Another camera center six cells along the horizontal axis has B at its trailing edge and C at its leading edge. At least five action steps separate them. A natural refresh, if eligible, is the last return to the second camera at least five steps later, prior to any possible A re-exposure since the BC observation and at least nine steps before the cue. Otherwise there is no third record. Geometry alone sets these times. The cue is the first later view centered on A at least nine steps after the first BC view. The future target is the first visit back to the second camera after that cue. A and C appear together in no 7 by 9 map view. The player may see either strip at other times. Only the specified records are offered to the diagnostic memory. Direction is canonicalized by ordering token columns. Screen position, distances and timings are checked in [features.py](features.py). The cue can be hard because the avatar covers its center.

This is a fixed-displacement visual association task inspired by [paired associative inference](https://arxiv.org/pdf/2001.10913). There is no physically meaningful identity of a strip across worlds. The experimental apparatus bundles four real trajectories for interference. It gives the learner directed strip pairs and a query, with temporal groups and a horizon, without any item ID, pose lookup, future reward, scoring label or answer menu. It supplies the question, not the intermediate B on the two-displacement trial. The position of the queried strip within a stored exposure is a built-in bias. Real observations from different worlds are deliberately mixed as distractors, not as a change to agent life boundaries. This does not measure spontaneous requests, vision under the deployed eye or solving a navigation route. Classes and position truth are used for eligibility checks and grading, never as fitting targets.

The [fresh trajectories](generate.py) use patched Classic with standard laws and the [corrected reset](../20261217_memory_design_review/base.py) from the earlier census. The 384 older histories are the standard-law 0.10, 0.25 and 0.50 strata. Within each, 112 worlds fit, 16 validate. No evaluation seeds from earlier measures are used as fresh worlds. There are 4,943 validation sequences and 33,532 fitting sequences. Replay uses the saved action tapes, matching positions, deaths and 63 local occupancy/terrain codes on every step of all 896 worlds. The renderer check compares one scalar and batched observation. Test worlds share the controller and laws with fitting but use four new batches at the prespecified keys. Total fresh data are 2.56M steps across 512 worlds. This comparison overrepresents exploring players and excludes the uniformly random stratum, so the numbers are not population estimates for a future AP1 corpus.

## Model and budgets

All inputs to fitted projections are world-1 checkpoint-10 **peripheral** tokens from the frozen encoder on the original images. Periphery tokens include the effect of the lighting gain control from pooled frame statistics. No additional sharp pixels are sent to the access network. Each ordered record has a left observation and a right observation of 21 tokens × 16 channels each. Here left and right refer to the canonical order along the displacement. Two stages of exposure, followed by an optional later update, are shuffled independently. The question is a real observation and a requested direct or indirect displacement. A separate period input permits asking about the earlier associations while later ones remain available.

Each model embeds a strip through the same trainable 336→128 projection with layer normalization and unit norm. Attention logits use learned temperature, contextual and local similarity, learned period terms and a null. There is no exposure to the correct row index. Computation includes the following two deliberate structural biases.

1. For contextual encoding, a new left observation can query earlier right observations, retrieving associated antecedents. This can make the new record accessible by a previous cue. Only observations in earlier periods are eligible. Against it, independently indexed entries see their own features. Even the contextual condition cannot change a stored observation's raw content. Derived keys are computed in a single vectorized pass over the available records with the causal time mask. They are mathematically available when encoded, and recomputed on demand rather than persisted between calls. The experiment tests permission to condition an address, not the cost or necessity of permanently writing it.
2. Both arms have two query computations. The parallel control sees only the local cue on its second projection. The refinement arm can incorporate the first read before making its second request. A learned horizon-dependent mixture of attention weights produces the forecast by weighting real right-side representations. Coarse period terms are free parameters, not a learned elapsed-time model. See [access.py](access.py). The code specifies how to perform these two operations. It does not demonstrate spontaneous discovery of the operations by a vanilla transformer.

The primary objective in [fit.py](fit.py) gives 62.5% to the observed later target and 12.5% each to direct A–B, present B–endpoint and retrospective B–endpoint reconstruction. No retrospective A–C query is explicitly taught. The retrospective period offset is shared, so its transfer to an indirect request is a further test. AdamW peak .002 after a 50-update warmup, then cosine reduction to 10%, decay .002 and clipped norm 1. Training sets contain four different worlds, selected uniformly and then sampled within each world. The same 2,000 batches, initialization seed and reordering are used for each arm per seed. No selection of best fit. The equal-parameter models have 93,117 slots each, including inactive or redundant parameters when a route is disabled. Evaluation checks mask invariance, order invariance, exact cut-path controls and no future inputs to the derived key. Activation replacement for the key comparison changes only the derived contribution, using the alternative antecedent binding with observed values held fixed. For retrieval the first result is interchanged between cues in the input to the second request. The interventions run in [evaluate.py](evaluate.py).

## Scoring and uncertainty

The test consists of 128 independent four-world bundles. Groups do not share primary-panel worlds. Each contributes 32 trials of all four cues. Shorter worlds reuse some observations. The target after revaluation is assessed against its competing endpoint by squared distance, with strict improvement required. No alternatives are given to the predictor as choices. A four-way check compares the predicted observation to all four endpoints only during grading. For the two-by-two crossing flip both pairings independently. For revaluation flip just the second pairing for the first two cues, add an unchanged exposure for the rest, and reverse which mapping was initially correct. The duplicate-endpoint control makes the third cue's outcome equal to cue one's initial outcome and leaves it unchanged. These recombinations only occur at evaluation. The model is never trained on a swapped binding. Order, time, familiarity and payload multiset are matched between the two counterfactual orientations.

The natural-change panel includes all 752 eligible actual changed rows, beyond the 32-trial cap in the primary score. Require identical clear terrain in the bridge at first and later BC and score only previously clear cells where the updated outcome changed and was later confirmed. The old-memory arm uses the same cue but omits the refresh. This is a before/after availability comparison, not two natural queries. Current versus historical choices compare the same two time-specific observations. Each row has three other-world distractors in the same stratum. Secondary resampling groups by target world, conditioning on those fixed distractors. Some distractors can be reused.

Average outcomes across three fits, then resample whole four-world groups 10,000 times. For the genuine changes resample target worlds and keep occurrence weighting. Percentile intervals are pointwise 95% except the six primary comparisons (three against I1 for natural token MSE and three for paired controlled switches), which also have 99.1667% marginal intervals for 95% Bonferroni family coverage. Training-seed uncertainty is represented by the individual fits and not in the bootstrap. MSE contrasts are unscaled. Proportion contrasts in the JSON are fractions. The arrays use I1, I2, K1, K2 order.

## Physical transfer

Use [physical.py](physical.py) with two shared noise draws per case and an intact AP1 checkpoint. Derive four sets of projected observation values from AP1's own context pass at the source image with a fixed center crop, reset pose, empty prior, neutral action, zero record, zero prior belief, empty temporal context and the original context corruption. Use the attention weights from the trained readers on the **corresponding source values**. No future image contributes to an earlier record. Place the weighted values only at the designated output strip through AP1's four ordinary memory interfaces. Leave other slots at the reset prior. Use the four-step physical sampler from [Phase 1](../20261217_phase1_evidence/draw.py). Score the peripheral output against the future sensor, and clear cells with the original S1 terrain reader. The real update panel in [real_draw.py](real_draw.py) also answers from the earlier and current records and scores historical recall. The after-the-fact time substitution arm is clearly separated from the original forecasts. This is a fixed-pose transfer test with the output aperture supplied by the task. It does not place the trained readers inside an otherwise ordinary AP1 trajectory. The measured advantage belongs to this controlled channel.

## Reproduction

Portable audit from the checkout root:

```sh
d=artifacts/experiments/20261218_association_factorial
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$d/verify.py"
```

The NumPy verifier checks batch hashes, group membership, blocked paths, 204 paired scores and intervals, selected physical labels and repeats. The compact archive averages the fixed 32 rows per primary bundle and column before storage, retaining the independent paired units, seeds and both sides of the intervention. Changed-cell labels and losses outside the scored mask are suppressed from this archive. Full prediction arrays and weights stay local. The same verifier with `--full` uses the local version.

To regenerate, use this checkout's environment, original AP1 checkpoint and S1 reader, and the old corrected action tapes in [the persistent review](../20261217_memory_design_review/REPRODUCE.md) plus [its screen replay](../20261217_revision_design/REPRODUCE.md). Start with empty local run storage as the collection and fitting scripts reuse completed files.

```sh
d=artifacts/experiments/20261218_association_factorial
mkdir -p "$d/run"
export PYTHONPATH=. JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/sacc-contract PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cpu_step() { CUDA_VISIBLE_DEVICES="" taskset -c 0,2,4,6,8,10 .venv/bin/python -B -u "$d/$1.py" "${@:2}"; }
gpu_step() { .venv/bin/python -B -u "$d/$1.py" "${@:2}"; }
cpu_step support
cpu_step generate
cpu_step collect --smoke
cpu_step collect
cpu_step features
cpu_step fit --cpu --smoke
gpu_step fit --smoke
gpu_step fit
cpu_step evaluate
gpu_step physical --smoke
gpu_step physical
cpu_step localize
gpu_step real_draw
cpu_step report
cpu_step compact
cpu_step verify --full
cpu_step verify
cpu_step figures
```

The actual collection interleaved CPU stages, preserving file boundaries. GPU fits took about 151 seconds. The two frozen physical passes took 72 and 144 seconds. The latter peaked at about 1.12 GiB of allocated GPU memory. These are diagnostic costs only. The first physical and post-hoc launch attempts had a helper imported from the wrong module and stopped before scoring. Fixing the import let them run. The first secondary localization readout incorrectly requested the two-step horizon on a B query. Corrected it to one and re-ran the diagnostic, then compared every raw field. Only the direct-weight diagnostics and their conditional summaries changed. The predeclared evaluator always passed the right horizon. Results here are the corrected version.
