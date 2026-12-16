# Independent checks on the AP1 diagnostics

Baseline e85549e8. See also [Claude's world report](../20261216_world_diagnostics/RESULTS.md), [eye report](../20261216_eye_finetune/RESULTS.md) and [the earlier CPU result](../20261216_ap1_stability/MEMORY.md). These diagnostic interventions use observed DEV histories, one world and a frozen eye tape. They do not change Saccade's acquisition or training.

## Long-held action and reward memory

**Confirmed on native GPU Mamba.** I repeated the blocked experiment on both panels, including a new control erasing an unrewarded occurrence of the same command in the same history. Each trial asks the world how likely a reward of at least 0.5 is on a repeated stone or furnace placement. The achievement has already been paid. Prior feedback and commands are edited one at a time in Mamba's input. The sensory frames, entire gaze tape, record, all other commands and reward inputs are held fixed. This creates inconsistent histories intentionally. It tests what the prediction depends on, separately from a causal claim about how the game would respond to the changed action.

In the original crossed comparison, subtracting the matching historical +1 compared with subtracting the other item's +1 raised the large-reward forecast by **59.29 percentage points** [54.94, 63.61] over 344 successful repeats in 172 games. Erasing the matching command versus the other command raised it by 82.97 points [79.58, 86.08]. On the 132 games with both successful and failed repeats the effect of the reward edit was 57.75 points on successful repeats and 7.75 on failures. The paired difference was 50.00 points [45.00, 54.94].

| Same-command comparison on successful repeats | Trials | Games | Replace rewarding command | Replace neutral command |
|---|---:|---:|---:|---:|
| Nearest eligible neutral occurrence | 272 | 162 | 82.598% | 0.0039% |
| Neutral occurrence before the award | 160 | 112 | 80.524% | 0.0030% |
| Neutral occurrence after the award | 206 | 143 | 83.574% | 0.0038% |
| Same placement actually succeeded but paid nothing | 81 | 70 | 75.053% | 0.0074% |

Each neutral control requires no achievement, zero total reward and at least 96 intervening steps before the queried command. The nearest matched subset had 0.0038% intact. The paired effect was 82.59 points [78.70, 86.16]. The stricter successful no-pay subset retained an effect of 75.05 points [66.31, 82.46]. The subsets overlap. In 72 of 344 positive trials there was no eligible neutral occurrence. On failed repeats the nearest neutral contrast was still 14.69 points. That residual is an imperfection.

This rules out an explanation based simply on deleting the motor symbol or remembering an attempt. A learned paid-once flag associated with the action is still a viable explanation. It establishes a specific ability to retain action-linked feedback, separate from a spatial store and from a general ability to infer a new reward law. The full GPU and CPU interventions are close in aggregate. The individual values are not identical. Across the five original conditions on the positive subset, mean absolute discrepancy over probability and return was 0.00094, maximum 0.067. [Raw statistics](reward.json) · [GPU script](reward_gpu.py)

## What happens inside the drawing process

The original CUDA probe's **marginal** detection rates reproduce exactly, including every day/night split and noised-input condition. The first pass starts from noise. Its output is a predicted clean estimate at an intermediate point, and may be ambiguous even when sampling ultimately produces a clear object. The world also receives the action, belief, record, position and place read, so this is broader than recent visual history alone.

**A scoring issue in the GPU diagnostic.** Its test for a detection in the 3×3 neighbourhood includes the central player position when the two are close. The S1 reader was fitted on 62 positions excluding that tile. The CPU script already excludes it. On the 300 empty scenes, the untrained central prediction assigned a creature at this position on 284 generated frames. This is not evidence of a creature appearing under the player. Masking this position before applying the same neighbourhood test changes some reported rates by up to 7.97 points.

I retained the original raw detections, then excluded the player position. The table below restricts the denominator to instances in which **the same simulator slot** is still active near its old position at the next step. A hit means a reader finds the same kind in the predefined 3×3 neighbourhood. Loss is a hit at any of the first three passes followed by a miss at the end, among those detected in the first three. The probe itself cannot establish individual identity from a generated frame.

| Opportunity | Cases | Pass 1 → 2 → 3 → 4 | Seen early, missing at final | Final hit | Real-frame reader | 75% signal, one evaluation |
|---|---:|---|---:|---:|---:|---:|
| Zombie | 294 | 228 → 241 → 254 → 257 | 9/265 | 87.4% | 99.0% | 95.2% |
| Cow | 291 | 77 → 158 → 245 → 254 | 4/249 | 87.3% | 98.3% | 96.6% |
| Skeleton | 292 | 39 → 89 → 188 → 208 | 6/193 | 71.2% | 93.2% | 84.6% |
| Arrow | 228 | 74 → 73 → 67 → 73 | **19/86** | **32.0%** | 93.4% | 56.6% |

Net growth in detection counts can hide individual losses. On the corrected tracked arrow panel, ten detections disappeared and four appeared between passes 2 and 3. Across all passes 22.1% [14.0, 32.1] of previously detected arrows were lost at the final pass. The larger issue for arrows is that 142 of 228 never registered during those first three passes. Night skeletons still showed a 19.1-point deficit versus real-frame detection [−26.1, −12.5] at 75% signal. These tests do not separate visual uncertainty from a reader operating off its training distribution.

**Empty scenes.** The 1/300 number measures a fixed 3×3 interior patch. Over all 62 eligible positions, 15/300 generated frames and 3/300 real frames had at least one false detection, +4.0 points [1.35, 6.74]. Fourteen of the 15 generated cases were on the boundary. An edge arrival can be a plausible alternative future. Reader hits alone cannot establish that all 15 were hallucinations.

[Original paired rows](detection.json) · [Corrected scoring](center_excluded.json) · [Reproduction and grading](passes.py)

## Late-game and stale-state probes

The level-by-level probe suggests a bottleneck in readily decodable information. Before and after average precision for the iron tool was 0.775 → 0.783 in AP1 and 0.791 → 0.827 in P1.5. Independent, finite-capacity multi-task readouts at four different levels cannot identify an update rule as the sole source of the gap. The current percept control includes reward and termination, the embedding probe reads the percept plus the record, and the pre-frame belief is aligned to the current label. A small projection gain or loss can reflect both availability and readability.

The 400-game split contains just **five diamond-positive games for fitting and one for calibration**, though the positive frames number 4,636. DEV has 12 such games. For the iron pickaxe there are 43 fitting, three calibration and 124 DEV games. Probe-seed agreement cannot compensate for very few independent positives. I would hold back a Mamba redesign until behavior and targeted factual interventions justify it.

I reproduced the count-ratio coefficient on the 310 stale returns, resampled by 117 games, and checked common old/new terrain pairs as covariates. The log count ratio had coefficient 0.198 with cluster-robust SE 0.083, and 0.193 [0.023, 0.363] with change-type controls. The coefficient for gap was −0.040 with SE 0.131 in the latter fit. The data support a count association and have limited resolution about recency. Correct new content was drawn 67.1% with the intact store, 40.6% with the prior and 66.1% after record removal. The intact minus prior contrast was +26.5 points [19.2, 33.6]. [Recomputed diagnostics](diagnostics.json)

## Danger on the same histories

The 30,000 S1 sample locations, commands and underlying recorded trajectories match across acquired and uniform looks. The saved draws contain 72 versus 35 deaths, with 84 recorded. The 37-draw difference is +0.123 percentage points [0.084, 0.167] over the paired panel. Negative-reward counts are 550 and 434 versus 573. The eye materially changes the outcome forecast. These are one-sample estimates. Causal attribution to particular missing creatures in an autonomous dream would require an additional matched intervention.

## Eye qualification with new random draws

**Keep the incumbent and change neither training knob on this evidence.** The quarter-rate head moves and tracks creatures. Re-scoring likewise has a measurable effect. Neither is a safe replacement for the already served v3521 head on this world under the stated visual margin. The rejected v4146 is a useful diagnostic comparator. The relevant replacement target is v3521.

I checked the logged parity differences over all five original metrics for checkpoints 2 through 10. The historical changes are conditional on the served heads the original run actually had. Refusing v2271 in retrospect cannot reveal which world and eye would have existed later. The new procedure does address the concrete issue that a challenger can be worse than its incumbent while competitive against uniform gaze.

For a stronger replay at checkpoint 7, I put the served head, original challenger, slow head and refreshed head on the same exact warm-ups, reciprocal tapes, frame noise and visual probes. The two experimental heads had bit-identical normalization statistics to the original. I required the original six comparisons per window to reproduce the previous report, predeclared 18 fresh draws, and ran all 24 without stopping on any intermediate reading. Maximum difference at six draws over the reported means and bounds was 0.000000492, consistent with six-decimal rounding.

This is the same monitor panel of 720 interior or ending windows. Visual comparisons use 362 distinct interior games. Reciprocal tape pairs give 12 random trials per window at the end, 8,688 interior comparisons. The bootstrap resamples entire games with all their draws. The intervals below use the release test's 5th and 95th percentiles (two one-sided 95% bounds). The lower bound against uniform must reach −0.0002. An upper bound against the served head below −0.0002 vetoes a candidate.

| Eye | First six, visual vs uniform | New 18, visual vs uniform | All 24 vs uniform | All 24 vs v3521 |
|---|---:|---:|---:|---:|
| Served v3521 | +0.001501 | +0.000868 | +0.001026 [+0.000060, +0.001906] | — |
| Original v4146 | −0.000804 | −0.001507 | −0.001331 [−0.002251, −0.000456] | −0.002358 [−0.003215, −0.001526] |
| Quarter eye LR | +0.000822 | −0.001059 | −0.000588 [−0.001425, +0.000203] | −0.001615 [−0.002249, −0.000963] |
| Re-scored examples | +0.000602 | −0.000509 | −0.000231 [−0.001200, +0.000683] | −0.001258 [−0.002003, −0.000559] |

Two different questions are resolved here. Versus uniform, neither new training variant establishes visual non-inferiority. Versus the actual incumbent both meet the criterion for **credible visual harm**. The new draws by themselves give the same rejection against v3521. At 24 draws, re-scoring improved termination log score over v3521 by 0.01035 [−0.00263, +0.02359]. The quarter-rate candidate did show small paired gains on changed reward (+0.00383 [0.00042, 0.00718]) and continued play (+0.00024 [0.00013, 0.00035]). Neither candidate established a termination advantage. Under the current rule an improvement on one output cannot compensate for visual harm. The quarter-rate and re-scored heads were *both* visually better than the rejected v4146, by +0.00074 and +0.00110. Since there is no independent continuation at the original rate, the relative contribution of optimization noise is unknown. The comparison between re-scoring and slow was +0.00036 [−0.00026, +0.00095].

The 24-draw diagnostic with all four learned heads sharing the same uniform controls took 30.8 GPU minutes for one checkpoint, excluding setup. The regular release evaluates fewer heads. It would be wasteful to run it at every qualification. I would specify two decision times (6 and 24), retain the published head through ambiguity, and only extend candidates which remain genuinely eligible and have an unresolved guard. Do not repeatedly peek for a favorable crossing. For a conservative two-look design, retain one-sided 2.5% tails at each planned look, keep the same non-inferiority margins, and simulate false releases and withdrawals before deployment, including the effect of several guards. In this replay the 2.5%/97.5% rule agrees on the decisions. This allocation addresses just two looks at a single contrast. Formal calibration across checkpoints, criteria and candidates is still open. The amount of episode-to-episode variance limits gains from more tapes. Repeatedly tuning against the same games also has risks. See [Howard et al., confidence sequences](https://arxiv.org/abs/1810.08240) and [Dwork et al., adaptive reuse of a holdout](https://arxiv.org/abs/1506.02629).

[Per-candidate measurements, fresh-only and combined](eye_results.json) · [Scoring code](eye_stats.py)

### Separating current and past vision with the probability forecasts

I replayed the same 30,000 decision times from the beginning of each game with each recorded acquisition tape. I crossed the final sharp observation with the entire earlier gaze history while keeping coarse sensor input, command, rewards and state alignment fixed. I integrated the outcome model's probabilities over reward bins and marginalised termination over the corresponding conditional forecasts. All 571 times when both tapes chose the same last window, the paired forecasts match exactly. These interventions reuse saved looks. The policy does not react to edited history.

| Earlier looks | Last look | Expected negative rewards | Expected deaths |
|---|---|---:|---:|
| Uniform | Uniform | 453.0 | 45.9 |
| Uniform | Learned | 522.7 | 63.9 |
| Learned | Uniform | 511.8 | 65.5 |
| Learned | Learned | 550.7 | 74.3 |
| Observed | Observed | 573 | 84 |

On a uniform history the learned last look adds 18.1 expected deaths [12.0, 25.3]. With a uniform last look the earlier acquired history adds 19.6 [14.6, 25.1]. Together the gain is 28.4 [21.0, 36.7]. The interventions overlap. The earlier effect is carried in the recurrent history given that the AP1 record here reads the same periphery. This establishes retention of decision-relevant information about danger. It does not identify the precise earlier object that caused a particular change.

On this probability scale the uniform shortfall is about **45%** of 84. The quoted **58%** is correct for the single sampled tape. With the learned eye, real-history death probability at night is 0.00365 versus 0.00424 recorded, paired gap −0.00059 [−0.00133, +0.00010]. That difference is less conclusive than on the sampled tape. The negative-reward gaps persist near a zombie (−1.08 points), a skeleton (−0.60) and an arrow (−1.24). This strengthens the case for preserving the learned eye and working on threat predictions. It does not establish that all of the multi-step danger shortfall follows from creature loss. [Exact probability replay](expected.json) · [Paired records](diagnostic_rows.npz)
