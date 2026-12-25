# Which eye belongs in AP1?

20 December 2026 · [Proposed design](STAGES.md) · [Bounded study](PLAN.md) · [Paired rows](pairs.npz)

**Use the existing one-way look readout and its two predictive signals.** The evidence supports visual and outcome credit. Keep a direct query by the eye out of this run. Allow effects of retrieval through the ordinary pre-look computation. Let actual action training start on the motor side in AW1. Measure what gaze contributes there before rewarding the eye for imitation. An improvement in task return from learning where to look remains an AL1 hypothesis.

## What was tested here

I reused the [December 17 archive](../20261217_active_recollection/RESULTS.md) from AP1 world 1. In every real state, all 49 possible locations were observed separately from an identical history. The belief was recomputed for each. The [collector](../20261217_active_recollection/acquire.py) scored next visual prediction and joint outcome, and cached two frozen motor readouts. The second readout has a different training treatment and shares the same world, so agreement is useful but does not constitute an independent population. A [simulator replay](../20261217_active_recollection/engine.py) checked factual commands and scored all 17 possible body actions with 16 fresh, shared random draws per state. Simulator outcomes and entity labels are used only to grade.

There are 4,579 test moments in 1,009 games, or 224,371 possible sharp looks. Ordinary results use one randomly sampled eligible moment per game within the first 256 steps. Of these, 549 have a demonstrated command instead of an injected random action. The death, changed-reward and return panels are enriched and can overlap. Inference integrates probabilities over all 49 alternatives. Uncertainty uses 10,000 resamples of entire games. The intervals are descriptive, uncorrected for the multiple comparisons, conditional on the fits and the earlier inspected archive. The first [parity check](parity.json) reproduced the old contrasts within 4.4e−9. This is not an independent repeat of the original gameplay study.

### Nine new fits

I ran the existing [Controller.fit](../../../saccade/predictive_eye.py) with the current AP1 optimizer, architecture, scaling and batch sizes. Each of three independent seeds saw the same 8,176 of 8,185 training sites in each arm. Sites are shuffled once by seed, nine left over after complete packets. Each fit used 608 all-location examples, 700 bootstrap updates, then 473 packets of 16 new sites with four distinct labels per site and four updates per packet, for 2,592 steps. As in AP1, the first cohort makes up half of the later training samples. The current study fixes the world, features and labels. The archive's enriched site composition, fixed gaze histories and one sweep differ from the real moving world and its online sampling. The world, motor reader and stores were not retrained. [Fit code](fit.py) · [Settings and logs](training.json)

The look token is a learned attention query over the current physical features of 49 windows. All features below are known before the new crop. Current uses the current frame with S4D, prior belief, position, lighting and previous action. History adds the eight-step temporal cache, including historical representations, with the current direct spatial contribution nulled. Full restores the current spatial read. All three use the same learned readout after the eighth block. None inserts an extra token inside every denoiser block.

| Gain over uniform sampling | Visual, nats per RGB value | Changed reward, nats | Death, nats | Expected one-step reward |
|---|---:|---:|---:|---:|
| Previously published v3521 | +0.000904 | +0.11138 | +0.27363 | +0.000088 |
| Current refit | +0.000425 | +0.10009 | +0.27187 | −0.000039 |
| History refit | +0.000424 | +0.10182 | +0.27357 | −0.000023 |
| Full refit | +0.000440 | +0.09946 | +0.27144 | −0.000035 |

The old eye had a different training budget. Its comparison is a reference, not an architectural ablation. Across the matched fits, full versus current gave +0.000015 [−0.000012, +0.000045] visual, −0.00064 [−0.00235, +0.00118] changed reward, −0.00043 [−0.00683, +0.00454] death, +0.000004 [−0.000021, +0.000032] one-step reward. Removing only the current place input from the full head had no resolved effect on those four outcomes. History alone did give a small, consistent changed-reward advantage, +0.00173 [+0.00018, +0.00348] over current. It did not improve ordinary joint likelihood or one-step reward reliably. Adding direct place evidence lost 0.00236 [0.00138, 0.00345] on that changed-reward score. [Scores and individual fits](refits.json)

That's a reason to test history again if a later architecture makes the contextual pass available at little cost. It does not warrant changing the contract or allocating a private search to the eye. The separate [Phase 4 query test](../20261219_phase4/RESULTS.md) did not pass. In the [live modulation follow-up](../20261220_joint_init/RESULTS.md), 14.2% coverage with the right response and 14.2% with a different world's response became 48.4% with no response. Those results concern particular implementations. Neither implies that memory-guided gaze is useless.

### Why keep two credits?

Recombine the two predictions at choice time without changing the trained head. The following are changes from the equal mix on the current-view refit. Positive is better in all columns. The intermediate choices were examined after the endpoint comparison.

| Outcome share | Visual | Changed reward | Death |
|---|---:|---:|---:|
| 0% | +0.000523 | −0.10323 | −0.21100 |
| 37.5% | +0.000166 | −0.01004 | −0.00664 |
| 50% | 0 | 0 | 0 |
| 62.5% | −0.000258 | +0.00764 | +0.00237 |
| 100% | −0.001467 | +0.02337 | +0.00350 |

The qualitative trade-off holds on the other two input sets. A 37.5% outcome share costs about one percent on geometric changed-reward likelihood. A 62.5% share costs more than the visual release allowance at the point estimate. Neither comparison is a formal release test. These are selection weights at fixed temperature. The training loss, rare-outcome sampling, and exposure of the world to the eye were not swept. [Weight sweep](weights.json)

## Are gaze and action coupled here?

A functional path exists. The same historical state leads to a distribution of actions for each possible look. To test its value, vary that look with everything earlier fixed. A commanded crop's coordinates, crop representation and detailed information can all affect the result. The blurred intervention keeps the same location and reduces acuity, so it is a more specific test of detail.

| Ordinary decision measurement | Estimate | 95% interval |
|---|---:|---:|
| Any two sharp windows change the most likely body action | 17.54% | 15.26–19.92% |
| Same comparison with every crop degraded to periphery acuity | 15.16% | 12.98–17.34% |
| Two independent uniform sharp windows disagree on top action | 4.72% | 3.97–5.50% |
| Sharp versus blurred at the published policy's locations | 1.75% | 1.30–2.26% |
| Published versus uniform action distribution, mean total variation | 1.74% | 1.61–1.87% |
| Published versus uniform, expected next reward | +0.000088 | −0.000377 to +0.000493 |
| Post hoc best location versus uniform, expected next reward | +0.00527 | +0.00416 to +0.00652 |

The last row maximizes over sampled simulator estimates after seeing the choices. It describes headroom for the existing controller on this panel, with maximization bias. It is no bound on future multi-step learning. [Coupling](coupling.json) · [Acuity control](acuity.json)

On 549 ordinary demonstrations, published versus uniform gained +0.00510 [−0.00076, +0.01121] nats on imitation, +0.00454 [−0.00118, +0.01037] on the other judge. The same-site acuity contrast gave +0.00308 [−0.00138, +0.00792] and the comparison with a uniformly chosen non-overlapping sharp site gave +0.00658 [−0.00047, +0.01391].

Within each of these moments, the two frozen motor readers agreed about the relative merit of the 49 looks, mean Pearson correlation +0.808 [0.793, 0.824]. But the motor reader's ranking by log likelihood of the demonstrated action correlated only +0.007 [−0.017, +0.031] with actual per-look joint outcome score and +0.009 [−0.014, +0.032] with actual visual score. Looking back with full information and selecting the best crop for the first judge raises the second judge by +0.0945 nats. The motor signal exists after the fact. Predicting that ordering before looking was hard. The earlier trained motor-credit channel with full features correlates +0.020 [−0.009, +0.048] with realized per-crop motor credit on these states. [Pre-look forecast check](regression.json)

## Should AW1 add motor credit to the eye?

Use the previous three full-information fits' pre-look estimates, without handing them the demonstrated action. Hold the two predictive logits fixed. Add the inferred motor advantage from the old three-output head with relative weight α against the mean of the standardized predictive channels. The combined score is (outcome + visual + 2α × motor)/(1 + α), temperature 0.125. Repeat in the same three-output network to check separation from changes to the predictive head itself. These earlier fits used a different, denser schedule than the nine new ones.

| α, full features and fixed predictive logits | Imitation log score | Second judge | One-step reward | Changed reward | Death | Zombie coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1/16 | −0.00009 | −0.00010 | +0.000039 | −0.00331 | −0.00130 | −2.4 pp |
| 1/4 | −0.00034 | −0.00035 | +0.000140 | −0.01457 | −0.00760 | −9.6 pp |
| 1 | −0.00342 | −0.00259 | +0.000266 | −0.07336 | −0.08968 | −38.9 pp |

Neither small nor large additions gave the required gain on the two motor judges. The positive immediate-payoff point estimates are real signals worth preserving. At 1/4, +0.000140 [0.000033, 0.000289] splits into +0.000089 from changing the set of 49 probabilities with the same window ranking, and +0.000052 from reassigning them to the motor-weighted locations. At equal priority, reordering alone explains +0.000187 of +0.000266. The same reordering reduces changed-reward log score by 0.022 and terminal score by 0.026. A control assigning identical sorted probabilities to each ranking therefore still shows a trade-off. [Dose test](motor.json) · [Reordering control](positions.json)

The previous [320-game test](../20261217_active_recollection/live.json) of the proxy motor ensemble found +0.102 [−0.209, +0.435] in 256-step return for the motor-weighted eye against integrated predictive gaze. On the [remaining 689 games](../20261217_active_recollection/replication.json) only the published-eye versus uniform contrast was repeated, −0.050 [−0.274, +0.184]. The actual AW1 tokens and AL1 policy have yet to be trained. Today's work regrades evidence, including real one-step branches. It did not rerun those live games.

## Checks and reproduction

Five current [gaze tests](../../../saccade/tests/test_predictive_eye.py) passed on CPU, including present-crop isolation, rotation parity, release behavior and checkpoint integrity. The new fits used the unmodified controller fitting function. [Verification](verified.json) reloads all nine heads, reproduces 2,019,339 pairs of predictions exactly and independently re-aggregates 1,248 paired estimates. Maximum difference 6.3e−9. A first verifier assumed the pair keys were tuples and stopped. It was corrected to use their actual string keys before reporting. Raw coverage labels stay outside all training.

With the original 20261217_active_recollection/run cache present, run from the repository root. The full row archives and fitted heads stay local. [Compact rows](pairs.npz) preserve the main contrasts with game IDs.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
D=artifacts/experiments/20261220_eye_decision
.venv/bin/python -m pytest -q -p no:cacheprovider saccade/tests/test_predictive_eye.py
.venv/bin/python "$D/fit.py"
.venv/bin/python "$D/compare.py" action
.venv/bin/python "$D/compare.py" refits
.venv/bin/python "$D/acuity.py"
.venv/bin/python "$D/controls.py"
.venv/bin/python "$D/weights.py"
.venv/bin/python "$D/verify.py"
.venv/bin/python "$D/pairs.py"
```

The stage proposal and experimental record are ready for review. No change to canonical code, qualification thresholds, training or Claude's experiments.
