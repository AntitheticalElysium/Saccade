# Phase 1 · Where AP1 gets an old answer from the right place

17 December 2026 · AP1 world 1, checkpoint 10 · learned place blend · frozen, next-frame DEV diagnosis

**The current estimate needs revision across viewpoints and inside repeatedly used viewpoints.** Correcting both at a single query cut prediction errors on returns after a witnessed change by **50.2%** [40.0, 60.3] in the original games and **61.8%** [51.1, 72.7] in other games. Both mechanisms had an effect even after the other had been corrected. No reliable winner between them emerged. The agent was given an evaluator's identification of outdated evidence for this test. Learning to make that distinction is still open.

[Protocol committed before collection](PLAN.md) · [Implementation](METHODS.md) · [Literature and previous experiments](SOURCES.md) · [Reproduction](REPRODUCE.md) · [Individual returns](cells.csv) · [Paired draws](paired.npz) · [View weights](donors.npz)

![Effects of changing which evidence reaches the model](attribution.png)

## The intervention

Think of a furnace built on grass. From some viewpoints the agent only saw grass. Other viewpoints were visited both before and after construction. Their regression can still mix the grass and the furnace even when their most recent visit was only a few frames ago. Both sets of viewpoints can correctly identify the same patch of ground.

- **F** keeps the factual [learned read](../20261217_learned_place_read/RESULTS.md). Its coefficients for match and log age were +0.8411 and −1.6761. This is a stronger reference than the original single-pose AP1 reader.
- **A** removes the first set of viewpoints from the blend and renormalizes the remaining weights. It leaves every stored value intact.
- **B** keeps the view weights. Where a viewpoint had clear sightings on both sides of the change, replace the older contributions at the corresponding slot with that viewpoint's own weighted clear post-change mean. Keep the learned strengths, total precision, priors and all other observations. Propagate this change through the actual ridge regression. The [implementation](separate.py) and [independent solve](refit.py) describe the operation.
- **AB** does both. A requires a surviving updated donor. B requires at least one mixed donor. Unavailable edits are no-ops, retained in the denominator. Neither edit inserts a target-frame value.

All interventions share the same real history from reset, published v3521 gaze, command, sensed displacement, belief, record, temporal cache and sampling noise. For the main effects only one location's evidence changes at the four stores' output, before the eight injections. The world actually generates a new physical frame. The probe scores the result. The real target was used to select a return where terrain still agrees with its last clear sighting. The change boundary and substitute vectors come from earlier observations. The use of privileged clear-sighting and terrain labels confines these interventions to diagnosis.

## Two panels, same conclusion

The original panel had 310 returns in 117 games. Its source was the first 4,096 S1 rows. The second panel took one return in each of 256 other games, by seeded selection before scoring. Both are from the same DEV split and trained world. Across them there were 436 distinct frame requests. Each intervention ran on 32 fresh paired draws per site. The original S1 noise was a separate replay control. Accuracy here means agreement with simulator terrain at a clear location, seen to change earlier, returning after more than eight steps. See the [manifest](manifest.json) and [full estimates](effects.json).

| Evidence at the target | Original correct | Other games correct | Original draws of previous terrain | Other games, previous terrain |
|---|---:|---:|---:|---:|
| F, learned blend | 80.32% | 85.08% | 10.07% | 7.35% |
| A, drop old-only views | 86.93% | 91.38% | 4.33% | 2.73% |
| B, revise mixed views | 85.41% | 90.53% | 5.82% | 3.76% |
| **AB** | **90.20%** | **94.30%** | **2.12%** | **1.18%** |
| Direct per-pose table, same weights as F | 81.13% | 85.17% | 10.12% | 7.31% |
| Table with AB | 91.17% | 94.37% | 1.95% | 1.17% |
| Only clear, updated writes, directly blended | 91.28% | 94.43% | 1.90% | 1.17% |
| Most recent eligible pose, through the store | 82.46% | 87.90% | 7.50% | 5.27% |
| Last clear write directly | 88.27% | 92.70% | 3.64% | 2.09% |
| Last geometrically visible write, including obstructions | 87.94% | 92.57% | 3.83% | 2.19% |
| Deliberately supply the previous distinct sighting | 15.33% | 15.38% | 79.45% | 80.14% |
| Empty this slot | 44.70% | 53.86% | 29.58% | 24.33% |
| Empty the entire current place read | 41.47% | 52.45% | 30.49% | 24.44% |

### Prespecified effects

The first two contrasts average the effect of one edit over both settings of the other. Gains in correct terrain are percentage points. Intervals for the three primary contrasts use 10,000 paired episode resamples with a Bonferroni correction for 95% family coverage. The second panel, plots and other intervals are pointwise 95%. Draws are averaged within a site. A game with several returns keeps that weight during resampling. These intervals concern sampling of games within the selected population, excluding training variation.

| Contrast | Original panel, adjusted | Other games |
|---|---:|---:|
| A averaged over B | +5.70 [3.59, 8.14] | +5.04 [3.64, 6.60] |
| B averaged over A | +4.18 [2.61, 6.11] | +4.18 [2.89, 5.68] |
| AB relative to F | **+9.88 [6.96, 13.24]** | **+9.22 [6.97, 11.61]** |

On the original panel, adding A after B gained 4.79 [3.22, 6.60] points. Adding B after A gained 3.28 [1.99, 4.84]. The corresponding gains on the second panel were 3.77 and 2.92. The interaction was −1.81 [−2.90, −0.88] and −2.53 [−3.61, −1.48]. The two edits sometimes rescue the same prediction. A alone minus B alone was +1.51 [−0.57, 3.61] and +0.85 [−0.84, 2.51]. Counting all errors in proportion to the amount of old evidence would be unjustified.

The original 277 targets eligible for A gained 7.39 points from A alone. The 305 eligible for B gained 5.17 from B alone. Among the 276 eligible for both, AB gained 10.76. In the second panel the counts were 231, 256 and 231, with gains of 6.98, 5.44 and 10.12. Reweighting each original game equally gives +9.48 for AB. Dropping any one game gives +9.36 to +10.26. The first and second halves of the 32 draws give +10.06 and +9.70. All 32 paired draw indices were positive on both panels. [Sensitivity](checks_changed.json) · [Conditional results](subgroups.json) · [Sequential contrasts](split.json)

### Two examples with different causes

These are deliberately selected extremes from [the full cell file](cells.csv), for illustration only.

- **Furnace, game 694, frame 868, slot 27.** Grass was last seen at 442, the furnace appeared by 443, and the last clear sighting was at 453. Of 29 donors, 23 old-only poses still had 73.3% of the blend. F predicted grass on all 32 draws. A restored the furnace 32/32. B alone and a direct table alone each scored 0/32.
- **Mined stone, game 99, frame 778, slot 62.** Ten old-only viewpoints had just 1.4% weight. Within seven mixed viewpoints the weighted pre-change fraction contributed 74.8% of the total blend. F, A and the direct table each drew path 11/32. B drew it 32/32. Asking the newest eligible pose gave 9/32. A recent address can still answer with an outdated estimate.

## What happens to the original mistakes?

![Distribution of generated terrain](outcomes.png)

The archived S1 comparison had 256/310 correct with the learned blend, 126/310 with the empty current read. Of the 54 errors, memory introduced four relative to that prior. On the other 50, both were wrong. An ablation counts the first class of failure and can overlook the second.

Reusing the original noise with paired interventions, AB gave **283/310**. It recovered all four harmful flips **and 24 of the 50 failures shared by the prior**. Across all 54 errors, the rescues included 23 of the 29 original reversions. One of the original 256 hits was lost. The packed replay matched the original hit/miss pattern at all targets, with two wrong classes changing to other wrong classes. [Audit](audit.json)

The primary estimate uses fresh draws to avoid relying on this one noise sample. On 9,920 paired draws, AB rescued 1,005 wrong answers and spoiled 25 correct ones. Of 1,952 initial errors, 947 remained errors on the same draw. The 999 predictions of the previous terrain fell to 210. Of those original 999, 735 became correct, 60 became a different wrong class, and 204 stayed on the old class. Six new reversions were introduced. Net reductions in immediate reversions account for 789 of the 980 net extra hits. Supplying old evidence directly reliably brought the old answer back.

The second panel gave 769 rescues and 14 losses on 8,192 draws. Previous-state predictions fell from 602 to 97. Supporting metrics agree in both panels. The mean terrain reader score for truth rose from .799 to .899 and from .844 to .938. Squared error to the current real peripheral token fell from .06535 to .03322 and .06979 to .02597. This last check uses the encoder outputs independently of terrain classification. The worlds' generated latents need not follow the real-frame probe's calibration. [Error counts](mechanisms.json) · [Paired residuals](split.json)

## Attempts to falsify the explanation

**1. Did the memory fetch the wrong physical location?** Every one of 16,334 chosen donor and slot pairs matched the physical location under an independent position and camera check, including 5,568 in the primary and 3,425 in the secondary set. This only covers selected donors and the present calibrated world. Four original returns and zero secondary returns had no aligned donor. All four had a recent pose scoring 1.0 against an older best score of .99846–.99964. The route requires the older match to at least tie. All four lacked an exact eligible pose. Recent geometric coverage can include the player or an obstruction. The four no-ops contributed 26 of the 972 AB misses. With sensed motion, the original S1 shift diagnostic matched the actual movement at 305 of 310 targets, including every one of the 54 misses. This says nothing about motion sampled during open-loop dreams.

**2. Is this a numerical artifact of the regression?** The four-store precision, projections and actual per-write strengths were logged. A separate float64 solve on all 566 changed returns reconstructed treatment deltas with median peak absolute discrepancy 0.0000195 and worst 0.001925. The repeated unchanged arm was identical. The [direct table](effects.json) additionally keeps the actual within-pose weights and between-pose attention while removing the ridge approximation. Applying AB on that table still adds 10.04 [7.58, 12.76] and 9.20 [6.97, 11.60] points. The mechanism survives complete removal of that compression. [Solve check](refit.json) · [Capture checks](quality.json)

The [earlier high-load finding](../20261211_orthogonal_place/RESULTS.md) remains relevant. For the original 254 returns with at most 256 distinct stored poses, the table alone gains 0.04 [−0.10, 0.18] points against AB's 10.20. For the 56 above that width, the table gains 4.30 [0.26, 10.61] and AB gains 8.43. These 56 come from just 16 games. The other panel has only five high-load cases. The table removes shrinkage, interference and numerical effects together. A persistent world could shift this balance.

**3. Did the equal-weight estimate mislead us?** Measured attention on old-only poses averaged 16.27% and the within-pose pre-boundary weighted fraction added 10.82% on the original panel. The second set gave 20.79% and 10.66%. These diagnostics classify eligible observations, average actual strengths across banks and exclude ambiguous donors from the two named contributions. The effective ridge coefficients can be signed. The fractions are neither exact contributions to the final tensor nor a division of blame. At ≥50% summed weight, AB gains 34.95 and 25.65 points. Below 20% the gains are 1.12 and 0.62. Excluding every query with ambiguous donors leaves gains of 10.03 and 9.29.

**4. Would replacing old evidence help everywhere?** On unchanged archived targets in the same frames, using the paired change time as a false boundary, AB changes accuracy by +0.075 [−0.265, 0.442] and −0.077 [−0.220, 0.052] points. There are 293 and 242 pairings, 488 unique game/time/slot triples, with both edits available in 201 and 149. In those eligible cases alone the gains are +0.12 and −0.13. The primary intervention on changed cells also changes mean accuracy on other clear cells by only +0.007 points. This is a direct spillover check on the current draw. It cannot detect damage from altering actual future writes. [Stable checks](checks_stable.json)

Blindly supplying the last clear observation *costs* 1.93 [0.60, 3.48] and 0.97 [0.39, 1.68] points on the stable pairings. On changed targets the direct last clear observation still trails a blend of verified updated writes by 3.01 [1.44, 4.76] and 1.73 [0.74, 2.94] points. There is value in retaining compatible evidence.

**5. Could a different pathway explain the recovery?** Zeroing the current S4D input changes F by −0.13 [−1.29, 0.99] and −0.46 [−1.95, 1.14] points. With direct clear updated evidence, the changes are +0.70 [−0.01, 1.49] and −0.12 [−1.23, 1.03]. Removing temporal context costs 3.47 and 2.94 points with factual reads, or 2.89 and 2.21 with clear updated evidence. These interventions can remove useful information and create unfamiliar inputs. They do not identify what the model would learn after retraining.

**6. What still goes wrong?** On real current inputs, the terrain reader correctly classified 304/310 and 250/256. On the last clear sensed observation the figures were 301 and 253. Restricting to cases with both observations decoded correctly and an updated source available gives the following.

| Readable, supported returns | Original | Other games |
|---|---:|---:|
| Sites | 292 | 247 |
| F error | 17.46% | 13.25% |
| AB error | 7.44% | 3.91% |
| AB error drawing the previous class, share of all draws | 1.25% | 0.56% |
| Wrong on the same draw under F, AB, direct updated blend and last clear write | 5.88% | 3.50% |

On the full panels AB was correct on its first estimate 92.19% and 95.02%, finishing at 90.20% and 94.30%. On the original 9,920 draws, 350 first hits became misses and 153 misses became hits. First estimates and final samples have different distributions. There is no basis here for changing the sampler. Even on real inputs a wrong reader can account for some persistent apparent errors. On the six real-sensor misses in the original panel there were 183 apparent errors after AB, 145 identical to the real reader's wrong answer.

The residual is concentrated. On the first panel AB scored 96.68% by day and 84.43% at night (light below .5). The second gave 96.63% and 90.00%. With the direct updated blend, the leading original confusion was mined stone drawn as sand instead of path (280 draws). This count includes repeated draws of the same locations. The leading second-panel confusion differed. Both panels contained crafting tables drawn as path. Error after an evidence intervention could involve how values were encoded, uncertainty in generation, lighting, or probe behavior. This experiment cannot identify a single downstream cause.

## How big is this problem in ordinary play?

In [the full 30,000 saved S1 draws](audit.json), 2,434 clear archived returns in 1,556 frames met the witnessed-change condition. They were **0.134% of clear cells, 6.86% of archived cells and 32.06% of archived mistakes** (444 of 1,385). Their error rate was 18.24%, versus 2.85% on other archived cells. They explain 1.02% of the 43,473 clear-cell errors. Fixing every one of those 444 errors alone would add just 0.0244 percentage points to overall clear-cell accuracy. This is why archived returns after changes need a separate endpoint. There were only six ordinary archived sites where the terrain instead differed from the last clear observation on return, four classified incorrectly. Generalization to unwitnessed changes cannot be determined here.

## Reproduction limits

The [original-batch replay](audit.json) matched all 566 target classes. Across 436 frame requests, 390 had some numerical difference from the saved periphery and 21 of 27,468 screen-cell predictions differed. The largest absolute component difference was .457. The replay is not bit-exact. The [packed comparison](replay_by_group.json) at old noise changed two incorrect target classes as described above. The physical sampler agreed with the full sampler on the shape-matched checks. Identical unedited repeats within the main experiment were exact. All primary claims use fresh paired sampling within the same implementation. See [reproduction and failed checks](REPRODUCE.md).

No complete alternate history was generated. Previous actions, looks, model states, learned keys, read coefficients and observation values were held fixed. This test targets *direct* effects at retrieval. It cannot distinguish a revised writer from an equally effective reader that resolves conflicts using separate traces. There is no estimate of training cost, policy value, self-fed stability or cross-life retention here.

## Implication for the converged design

The result supports [section 9](../../../saccade/design/EYE_AND_MEMORY.md#9-decisions-converged-17-december-the-user-codex-and-claude). Phase 2 should require a changed observation from one viewpoint to revise the expected answer from another, while keeping evidence for the older event independently recoverable. Preserve compatibility across repeated consistent observations. Compare against both the factual learned blend and a latest-observation alternative. A model that simply overwrites could look strong on changed targets and regress on stable ones.

The principle from [targeted fast-weight updates](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf) is useful only once we say what is being revised. An update solely to the last camera address leaves other addresses free to answer with old content. A learned common place representation or matching among preserved encounters could meet the requirement. The distinction between [change and noisy evidence](https://www.nature.com/articles/s41467-024-53459-z) is a reason to test temporary obstruction and contradictory sightings explicitly. [Overlapping learning and reactivation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2847013/) motivates separately evaluating recall of the earlier event. No implementation has won that test yet. The learned spatial representation should carry the generalization. The Classic grid and terrain labels belong only to the evaluator.

**Stop here for discussion.** No changes to the model, eye, data collection or training recipe. Encounter recall, the regional-yield census, retrieval into belief and delayed gaze credit have not run as part of this phase.
