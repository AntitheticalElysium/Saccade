# P1.5 increment regressions

**The physical training stream contains the examples.** F4, HUD-Change, F5, F6, F6.1 and P1.5 used the same manifest, training split and 25.6M-frame budget. Comparing every row of their saved gaze traces gave zero differences in target frame, episode instance or uniform fixation draw. The selected learned windows differ. We counted actual visits to each event in these traces, excluding the held-out monitor.

| Event | Distinct train transitions | Actual training exposures | Native exact increment F4 / F6.1 / P1.5 |
| --- | ---: | ---: | ---: |
| Stone 2→3 | 8,496 | 89,210 | 96.7 / 83.5 / 68.3% |
| Wood 2→3 | 15,084 | 158,377 | 99.3 / 92.5 / 88.3% |
| First wood unlock | 6,671 | 70,027 | 100.0 / 98.2 / 93.0% |
| Coal 1→2 | 2,555 | 26,829 | 94.5 / 9.6 / 11.7% |
| Iron 1→2 | 1,718 | 18,028 | 93.2 / 6.2 / 16.7% |
| First iron pickaxe | 1,045 | 10,960 | 80.8 / 78.6 / 72.4% |

Native rates are from identical DEV histories, four shortcut steps and matched evaluation machinery. Mining rows require a recorded exact increment under a feasible DO, and the wood unlock row intersects the mining bank with true first-unlock frames. The broader actor-interface evaluation is a different cohort. Its P1.5 first-wood reward probability is 88.0%, against 95.4% for F6.1 and 99.7% for F4. One trained world seed per recipe. Intervals in RESULTS.json resample parent episodes, conditional on these worlds.

Training gaze covers the stone digit on 21.5 / 39.2 / 28.1% of those exposures, and the first-wood digit on 48.5 / 56.8 / 52.9%. F4 is strongest despite fewer fixations on both digits. P1.5 covers the repeated coal and iron digits more than F4. These are measured looks on the event frame. The physical denoiser reads fine evidence indirectly through memory, so this does not isolate the effect of training fixations or gaze history.

## Where the error occurs

- Stone 2→3 is a **copy error**. P1.5 clears the faced stone on 98.0% of the 600 futures, keeps the old digit on 31.3%, and clears without the exact increment on 30.5%. The frozen reader reads the recorded next digit correctly throughout this row. P1.5 minus F6.1 exact increment is −15.2 points [−21.0, −9.5]. Stone 1→2 improves from 74.8% to 94.0%, and stone 5→6 from 34.0% to 55.7%. The regression is transition-specific.
- At coal 1→2 the faced cell clears 98.2% of the time, while the digit is copied in 88.3% of futures. The corresponding iron 1→2 increment improves over F6.1 but remains far below F4. P1.5 improves first coal and iron relative to F6.1. Their large gap to F4 predates P1.5.
- For first wood on the mining subset, the head assigns 99.98% unlock probability when given the recorded successor, 99.99% when the generated digit is right, and 0.61% when it is wrong. F6.1 assigned 66.9% on its few wrong-digit futures (four draws). Its higher unlock probability on this subset combines more correct generations and more reward mass despite a wrong digit. The intervention below isolates this dependence inside P1.5.
- First iron-pickaxe appearance falls from 78.6% to 72.4% versus F6.1 (paired change −6.25 points [−14.1, +1.8]). Jointly adding the tool and spending **all four** materials rises from 14.5% to 59.7% (F4 30.0%). Given the correct tool digit, P1.5's reward head assigns 99.8% unlock probability. Mean reward on the actual successor is 97.6%. Appearance and recipe coherence need separate scores.

## What the earlier coverage work established

F3's increment success tracked (item, count) exposure at Spearman 0.91. F4 drew the scarce below-five transitions on the same original corpus, establishing that the available data could support them. The first sharp mining decline in this family is F4 → HUD-Change. At identical physical exposure and seed, coal 1→2 went from 94.5% to 16.1% and iron 1→2 from 93.2% to 2.6%. The grounding change trained from scratch and the learned gaze diverged, so this localizes the discontinuity to the training recipe and its downstream effects. Later removal of the change map did not restore these transitions. P1.5 still shows an association between event frequency and absolute success (Spearman 0.80 over 27 adequately represented strata). Frequency barely orders P1.5's changes from F4 (0.13). The fixed-budget data-diversity arm F2.1, which changed both distinct contexts and repeated exposure, is a separate result.

See [earlier item/digit geometry](../20261106_determinant_curves/RESULTS.md), [F4](../20261106_p1f4/RESULTS.md), [HUD-Change](../20261109_p1_hud_change/RESULTS.md), and [the F2.1 data comparison](../20261105_consequence_trace/F21_READING.md).

## Frozen model tests

**More sampler steps recover almost nothing.** On matched noise and 48 histories × 8 draws per cohort, going from four to eight steps improved exact increments by 0.0–0.52 points. The largest upper 95% bound was +2.08 points. On stone 2→3 the change was 60.7→61.2% on this smaller bank. The first clean estimate already moved only 0.64 of the recorded digit step, compared with 0.97 for stone 1→2 and 0.14 for coal 1→2. The endpoint projection and the fitted digit reader agreed on the K4/K8 success rates in all six cohorts.

**The missing digit accounts for the unlock miss on tested copied frames.** With all other generated tokens fixed, the head's mean unlock probability was:

| First unlock | Native copied-digit draws | Native P(unlock) | Real next digit | Previous digit sham |
| --- | ---: | ---: | ---: | ---: |
| Wood | 26 | 0.6% | 99.8% | 0.7% |
| Coal | 125 | 9.9% | 98.6% | 9.5% |
| Iron | 237 | 3.3% | 98.1% | 3.3% |

The patched digit was recognized in every one of these draws under the generated lighting. The untouched head re-score reproduced the production result exactly. Replacing a correctly drawn digit with the previous digit suppressed reward in the reverse direction. This shows that the existing head can react to the missing visual consequence. No claim is made that this edit is a deployable remedy.

**The model also misses familiar training histories.** Each row uses 48 matched train/DEV pairs, eight draws per history, and the same recorded-history evaluation gaze. Every selected TRAIN transition was visited exactly 10 or 11 times during P1.5. Matching holds current count, feasible mining, facing direction, previous DO status, day/night and count-age band fixed, then favors nearby scene covariates.

| Increment | Matched TRAIN | Matched DEV | Train − DEV (95% interval) |
| --- | ---: | ---: | ---: |
| Stone 1→2 | 94.3% | 95.3% | −1.0 pp [−6.8, +5.1] |
| Stone 2→3 | 68.0% | 60.7% | +7.3 pp [−2.3, +17.6] |
| Coal 1→2 | 17.2% | 12.8% | +4.4 pp [−0.8, +9.9] |

The train/DEV intervals leave room for a generalization gap. They also show that the bulk of the error can occur on familiar physical histories. Learned training gaze varies across visits, and the matching does not equate all history covariates.

## Interpretation

The same examples can produce very different increment skill across training recipes. The immediate failure on these tests sits in the denoiser's digital update, often with the correct map consequence already present. The individual training change responsible for P1.5's new stone and wood dips has not been isolated. Rarer events and contexts can still benefit from coverage, especially in P2's different exogenous bank. Continue frozen S2 and keep exact increments, false changes, and clock timing as matched readouts for the next one-step training comparison.

Reproduction uses the project Python from the repository root and the existing checkpoints, data and traces. Set `PYTHONPATH` to the root and `JAX_PLATFORMS=cpu`. Run analyse.py on CPU, then frozen.py and familiar.py on CUDA with `MAMBA_DETERMINISTIC=1`. FROZEN.json and FAMILIAR.json carry the checkpoint hash and selected row identities. The CPU analysis joins checked native panels on their exact transition IDs.
