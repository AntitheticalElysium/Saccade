# Reproducing the Phase 4 tests

These are interventions on real histories. The actor never picks commands in this study. The primary decisions are in [the lock](LOCK.md). The [additional tests](SUPPLEMENT.md) are diagnostic. Access to Claude's latest Phase 3 weights is via the frozen test fixture at step 1800. Replacing that file on a later run requires a fresh output directory, including all per-world parts. The published v3521 tape is fixed before the stored crop changes.

## Access before looking

[traces.py](traces.py) re-encodes only recorded history for the [old all-choice trial](../20261217_active_recollection/MECHANISMS.md). It checks times, action labels, and that the recorded fixation at the time matches the one used by that trial. Its prefix starts at the first observation. The two fits share the trial's pre-look physical features including the actual temporal context and aligned place read. At this stage the place read is the earlier learned blend. The labels are already computed. The historical window ends at observation 255 or earlier. This means the direct request has no chance to help with returns across lives in this fit.

The additional reader in [query.py](query.py) pools the 49 window features into the same 48-dimensional scene representation as the existing look head. It asks once. Each completed earlier transition is addressable by its before/after sensory representations, command, reward, termination, log age and the learned spatial phase difference. The answer can also carry the actual acquired fine evidence and window. Two attention heads have explicit nulls and two consider entries from newest to oldest, leaving unused mass on zero. One initially zero projection adds the result to the scene token. This lets a trained request contribute nothing. It still costs a lookup. All arms have the same common initialization, optimizer, minibatch order, labels and stopping rule. All 49 windows contribute to the two within-scene centered credit channels, normalized on TRAIN. Temperature 0.125 on the sum. No action credit or special training target.

Compare the direct reader to an independently trained reference with that branch omitted and to the same model with its branch silenced. For the wrong-evidence check, rotate the values by half the available prefix within a game, retaining keys and timing, recomputing the response. No later facts can enter that operation. We also perturb padding and require identical logits. This identifies a dependence on correctly bound contents. Constant or pooled signals might survive it. The published eye supplies a separate comparator. Exact integration over look probabilities avoids sampling a single look in this test.

The old split has 1,800 TRAIN, 300 validation and 1,009 DEV games. Each has an ordinary sample. Additional outcome and return samples are enriched. For visual credit there are two noise draws and we require sign consistency. A paired episode bootstrap follows averaging the three retrainings. This estimates uncertainty over the evaluation episodes, excluding variation from training new worlds.

## New histories

[fresh.py](fresh.py) calls the Phase 2 collector with four unused groups of 24 persistent Classic worlds and 1,200 commands per world. It checks separation by map digest against all 312 previous worlds and one another. No new world supplies teacher labels for the direct reader. We use the AP1 checkpoint-10 encoder and published eye v3521 at inference share 1. Frame zero in each life follows the existing uniform convention. Half the worlds use ordinary laws, half vary three resource yields. Check the [acquisition records](acquisition.json) for digests and stream lengths.

[sites.py](sites.py) draws one lag per ordinary stratum and one eligible source for the lag, per world. It also samples a source and later destination in a different life when available. Require eight frames in the current life at a source. Eligible returns pick a visible, unobstructed target after a gap greater than eight with the same registered place. Intervene at the last prior sighting. Return and cross sample independently of whether a change occurred. The enriched change panel is descriptive and may overlap them. Its membership requires a previously observed change and an unchanged, clear target thereafter. These are conditions on real future opportunities. No controller is given the future. The same-life panel and the later-life panel are reported separately and pooled by site. The estimator conditions on follow-up, not a uniform distribution over the entire state space.

[opportunities.py](opportunities.py) counts all corresponding eligible cells, including multiple targets per source, and integrates the 49 possible uniform window placements exactly. Coverage describes where an already-trained eye happened to look. The count does not tell us whether it made the right choice. The occupied flag in the original [collector](../20261217_revision_design/replay.py) covers cows, zombies, skeletons and arrows. Night here means light less than 0.4.

## One look, twelve switches

[replay.py](replay.py) executes the trained Phase 3 belief, the trained spatial reader and the four-step physical sampler. It uses the same eight-frame conditioning reconstruction as the Phase 3 judge. Those eight periphery and glimpse frames have previously carried belief and record and no extra place injection when reconstructing their temporal keys. The place read is live on every scored target step. This is a test of the Phase 3 judge, with the same limitation on prefix computation. It is not a complete shadow deployment with recurrently generated scenes.

1. A is the published choice. B is an independent uniform window disjoint from A. Both spend exactly one sharp look. A uniformly sampled disjoint location is a harder allocation comparison than changing only focus. Its distribution differs from uniform over all windows.
2. Deliver A or B at periphery acuity instead. Use the actual per-cell downsampling then bilinear enlargement followed by the same foveal encoder. It retains the location and an extra representation of that area. Enlarging cannot invert the periphery's downsampling. The sharp-minus-blurred score estimates the consequence of acquiring extra detail there.
3. On return cases, choose a window uniformly among those covering the prior cell and a disjoint miss. Run both sharp and blurred. These use hindsight. On ordinary cases their placeholders are ignored.
4. Cross the spatial writes and belief branches in both directions. Also keep B's sensory input but restore A in the two adjacent transitions read by Mamba. For delays up to eight, the sensory/record/temporal branch includes recent image history. The record in this checkpoint consumes periphery alone and is identical in all branches.
5. Repeat A, including all updates. The equality checks are done per draw. Check the belief before intervention and the delay to the first eligible encounter. Verify the alternate transition payload by rebuilding a whole-world Phase 3 archive. Compare predicted beliefs with a second evaluation using the earlier 256-frame chunk size. This is a numerical tolerance check because of mixed precision. At 128-frame chunks we re-run all six mixers, preserving full carry and resetting at the actual life boundaries.
6. The physical writer is recomputed at the source with the identical 7/8 signal corruption in each branch. At all other times the same raw observations and fixed later looks give identical archived spatial writes. The changed item is substituted through a private row per arm. The timestamps and match lists are invariant. Recompute the keys, each denoising-layer query, the final context and target samples. Average the relevant cell's weight on the intervened row across the heads and four banks of the final sampler step. A large weight alone cannot establish causal utility.

Periphery MSE compares against real observed tokens. The local error concerns the returning cell. A separately fitted terrain classifier judges the four-step generated draw. The sharp-region log score conditions on the real coarse view corrupted at 7/8 signal, a noisy glimpse at zero signal, and real illumination at the pixel head. It asks about fine prediction given substantial evidence already supplied. It is different from drawing the scene from scratch. Joint outcome is the reward log probability plus the log probability of the observed continuation given that reward. Do not carry returns through death. [grade.py](grade.py) uses world-block resampling with 10,000 draws for the results. The two delayed primary tests use two-sided 97.5% intervals individually. Other intervals are exploratory.

[loop.py](loop.py) replays a full prefix and allows the eye to select fresh crops over the next eight decisions with the same random variates on both sides. Here the eye uses the Phase 3 belief, with the same published weights and current-frame computation. The spatial reader has no direct connection to that published head. A second test removes all encounter reads or earlier-life access while retaining the factual observation tape. A zero prior is a positive sensitivity control. This secondary test follows factual commands and evaluates outcomes and gaze, without generating future commands or future peripheries.

## Reproduction

From the repository root with the same AP1, Phase 2, Phase 3 and all-look archive installed. Run the GPU jobs sequentially. The collector reproduces the same law assignment and environment RNG as the earlier trial, advancing to new world IDs. Use a clean scratch run directory for a different model or corpus. The CPU sampler check checks I/O with recorded priors only and cannot produce a Phase 4 result.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=artifacts/experiments/20261219_phase4
mkdir -p "$d/run"
.venv/bin/python "$d/fresh.py" collect
.venv/bin/python "$d/fresh.py" encode
.venv/bin/python "$d/sites.py"
.venv/bin/python "$d/opportunities.py"
.venv/bin/python "$d/traces.py"
.venv/bin/python "$d/query.py" --cpu
.venv/bin/python "$d/grade.py" query
.venv/bin/python "$d/specific.py"
.venv/bin/python "$d/replay.py" --smoke
.venv/bin/python "$d/replay.py"
.venv/bin/python "$d/grade.py" paired
.venv/bin/python "$d/checks.py"
.venv/bin/python "$d/before.py" test
.venv/bin/python "$d/sword.py"
.venv/bin/python "$d/drift.py"
```

The six matched head fits used CPU in a single run. If regenerating, avoid reusing any earlier GPU head snapshots as CPU results. The first CPU attempt exited before saving a fit. The CPU-only sampler wiring check initially tripped the GPU-specific sharp-feature tolerance because FP32 and mixed-precision foveal encoding differed by .0029 RMS. Only that CPU diagnostic allows .01. All GPU results retain the .002 tolerance. The first GPU check compared with the original Phase 3 scorer at .00721 RMS on normalized 256-wide beliefs, with .000035 RMS on the re-encoded sharp crop. Equality checks for paired replicates are much tighter.

## Supplementary checks

The [conditioning correction](CONDITIONING.md) was executed after the initial analysis. A name collision with the Phase 2 module named replay stopped the first driver after acquisition and sampling. The scoped driver now prioritizes its own directory. The underlying histories were reused, with the encoded features and all measurements recomputed. Run the following additional commands in the same environment. The repetition takes the same 96 test worlds. It is a sensitivity check, not a fresh confirmatory sample.

```bash
.venv/bin/python "$d/leverage.py"
.venv/bin/python "$d/visit.py"
.venv/bin/python "$d/noise.py"
.venv/bin/python "$d/canonical.py" acquire sites coverage visits
.venv/bin/python "$d/canonical.py" replay summary cue loop detail cache
.venv/bin/python "$d/rank_audit.py"
.venv/bin/python "$d/figure.py"
```

[visit.py](visit.py) counts a cell as covered if it was inside any chosen crop in the previous uninterrupted same-life visit. The uniform probability is one minus the product of miss probabilities on all those frames. The cell need not have retained the same appearance during that period. This is an upper measure of spatial coverage, not proof of retaining the latest content. The target and observation filters match the last-view census.

[before.py](before.py) computes each current-frame pre-look feature from the published prior and fixed previous actions, using the same corruption variates as encoding. The stored inputs are quantized, so report exact fixation agreement. The fitted diagnostic normalizes inputs with published scales and uses a feature difference without intercept. Each held-out world is predicted from the other three batches on the other physical noise draw. [rank_audit.py](rank_audit.py) also compares to simply keeping the original look. Uncertainty on these post-hoc diagnostics is over scored worlds. It does not include refitting or adjust for selecting strata.

For the independent natural-tape test described in [TRANSFER.md](TRANSFER.md), run `.venv/bin/python "$d/transfer.py"` after generating corrected histories. It uses the original learned tape and compares three inference switches. Keep all four physical steps and two independent paired noises. Also test a future glimpse prediction given the real coarse scene at 7/8, the same one-step setup as the visual teacher. The per-slot spatial read is left intact on the coarse tokens in the selective switch. At every block only its direct contribution to the nine fine tokens is zeroed. Assert exact equality of both sampled physical outputs (periphery and light) across this switch on every draw. No new model is fitted in this analysis. The ordinary probe samples one uniform window per target. A cell that returns gets a probe including it. Interpret the latter as a selected test of the mechanism.

The [cache write comparison](proxy.py) uses two noises at a fixed signal for each grade, a real AP1 prefix belief and the Phase 3 spatial reader in the same scorer. The two timing protocols share the same frame and noise seeds but their factual acquisition histories can differ. The iteration over eight flows is analytic enumeration of the outer signal choice with Monte Carlo estimation of the within-level spread.

Run `.venv/bin/python "$d/draw.py"` to replace the partly observed scene with a sample from pure noise, then run all four glimpse steps under that sampled scene. Both conditions have identical generated scene, lighting, and chosen probe coordinates. The probe is fixed externally to compare the same nine predicted tokens. Re-evaluating the physical tokens in each call supports the Phase 3 hook. Verify they match between arms. This is one generated frame after factual history, never a rollout trained on itself. In addition to paired draw MSE, record the two-sample energy score (RMS distance to the target minus half the RMS distance between independent draws) to expose reductions in error bought at the expense of spread.

Run `.venv/bin/python "$d/verify.py"` last for comparisons against the saved arrays. Analysis assumes a single frozen world with one trained Phase 3 reader. The two encodings use identical maps, intervention times, target cells and physical noise. The comparison is paired and does not double the world count.

The additional control in [specific.py](specific.py) recomputes the requested branch for each of the three query fits, requires the resulting probabilities to match those saved and replaces the response by the corresponding mean validation response. Calibration is the least-squares slope of centered within-scene credit on predicted credit in each channel, evaluated across the diagnostic DEV mixture. The confidence intervals use the same game-block calculation as the primary comparisons.
