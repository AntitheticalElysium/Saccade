# Rare-outcome gaze regression

## EDA

All figures compare sharp alternatives on the same history and real target. On the original training tape, the median reward-score range across gaze sites is 0.00078 nats on regular scenes and 0.150 on negative scenes. On the archived evaluation tape it is 0.00087 and 0.188. Four uniformly sampled alternatives recover about 48% of the best attainable negative-outcome gain on the archived evaluation tape. The upper tenth of negative scenes supplies 47% of that oracle headroom. In the new final 192-episode panel, the highest quarter of outcome-sensitive states supplies 77% of the old candidate's same-history deficit and 85% of the dense live candidate's deficit. Outcome rarity alone does not measure how much a sharp crop would improve the forecast. [Within-scene EDA](run/tape.json) · [High-opportunity tail](run/credit_tail.json)

## Separate label sparsity and live adaptation

On the fixed archived TRAIN/VAL/DEV features, fitting four reward labels and four visual labels per scene gives negative-outcome gains relative to the original head from −0.0219 to +0.0226 nats across four declared seeds. Replacing only the reward labels with all 49 narrows the range to −0.0063 to +0.0089 nats. Fitting all 49 for both gives −0.0008 to +0.0045. The architecture, features, scene indices, initialization, scales, minibatches and optimization budget are common in that control. The reward-only density increase can be computed with crops, Mamba and the reward head. Its marginal cost excludes more world denoising. [Matched tape fits](run/tape.json)

The own-history comparison initializes a sparse and dense reward head on the same 603 sites and warms both with equal steps. It trains both over the same four ramps and 834 new sites with kept older labels and matched per-round optimization. Unlike the tape comparison, they choose and see their own crops. On 192 new episodes from the original FINAL split, cross the five frozen heads over each acquired pre-look state. Use all 49 counterfactual rewards to compute exact same-history expected value, and also measure the actually drawn look's outcome. No held-out scene enters the updates.

| Head relative to original | Expected reward on the original head's histories | Its histories, choices from original head | On its own histories, actually drawn look |
|---|---:|---:|---:|
| Previous balanced candidate | −0.0229 | +0.0042 | −0.0420 |
| Dense reward, sparse visual, no live updates | −0.0013 | −0.0030 | −0.0201 |
| Sparse reward after equal live training | −0.0182 | +0.0023 | −0.0387 |
| Dense reward after equal live training | −0.0184 | +0.0008 | −0.0359 |

The dense live head loses on identical original histories (95% CI [−0.0367, −0.0061]), with little separate effect of the acquired history by the original policy ([−0.0114, +0.0133]). The old −0.111 result from the separate DEV guard is larger than this FINAL rerun. Denser reward labels restore the fixed-tape fit, but density alone leaves the failure after live updates. The failure follows how the updated head scores looks rather than mostly following the change to observed history. [Crossed FINAL replay](run/final.json)

## Separating the outputs and constraining their updates

Follow-up correction on 12-05. The split-output and anchor fits in this section used unit loss scales when restoring the frozen head. The earlier live sparse/dense factorial initialized valid scales separately. Treat the two results below as confounded and use the scale-corrected follow-up for the decision. [Corrected fits](../20261205_eye_budget/RESULTS.md)

Give each alternative the same 728 fresh sites and initial dense bootstrap. Splitting visual and reward readouts helps less than leaving the bootstrap intact. On the separate regular-scene panel, expected future visual score relative to the original eye is −0.00014 for the bootstrap, −0.00329 for the joint update, −0.00218 for the split update, and −0.00218 when the reward head is held fixed during the visual update. The confidence intervals for the updated policies exclude zero on this panel. On the separate rare panel, the dense bootstrap is +0.0073 reward nats [−0.0110, +0.0296]. Its split-head and frozen-reward comparisons are inconclusive for rare gain.

For the last-layer update, vary the prediction-space anchor against the broad original tape. Every tested strength trades off both scores negatively on validation. A large anchor brings the held-out unconstrained rare loss from −0.0716 to +0.0103 nats relative to the original eye, essentially the bootstrap value +0.0098. It does not add evidence for passing the visual and rare gates together. The held-out event sample uses episodes from the reserved monitor split in addition to fresh DEV and FINAL episodes. [Split-output comparison](run/split.json) · [Anchor strength sweep](run/ridge_val.json) · [Disjoint comparison](run/anchored.json)

## Staged controller change

Collect all 49 alternative scores only on the bootstrap cohort. The per-site prefix, future query and diffusion noises are shared across blocks of up to four alternatives. Pause gaze candidate updates after the bootstrap fit until its own independent release evaluation has passed. After a real release, fresh labels use four alternatives and update a shadow head alongside replay from the dense bootstrap. The active policy still advances only after an independent guard. This protects a qualified eye from unchecked live updates. The production release still needs evidence for the exact AP1 version, and the main recipe remains unchanged.

[Opt-in recipe](../20261205_ap1_canonical_preflight/shadow_candidate.yaml) · [Credit implementation](../../../saccade/gaze_credit.py) · [Controller](../../../saccade/predictive_eye.py)

The real P1 startup/restart fixture with four place stores covered an initial rejected publication, a retry of the identical dense candidate and sparse replay after an accepted publication. The monitor bounds are synthetic for this control-flow test. The fixed dataset produced 7,168 bit-equal fixation records, and controller, belief, record, place, stream and RNG state matched exactly. The largest weight difference was below 6.3e-7 across both cold restarts. Peak allocated CUDA memory was 3.78 GiB on this fixture. The CPU Saccade suite passed 82 tests with 8 CUDA-dependent skips. [Restart comparison](../20261205_ap1_canonical_preflight/run/dense_bootstrap/repeat_resume.json) · [Two cold restarts](../20261205_ap1_canonical_preflight/run/dense_bootstrap/two_cold_restarts.json)
