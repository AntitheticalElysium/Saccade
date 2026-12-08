# Gaze teaching budget and optimizer depth

## Equal counterfactual count

Expected gains in nats versus the original eye on the complete held-out teacher tape, averaged across four seeds. All arms use an 80% learned fixation mixture and the same normalization and action temperature. The principal comparison matches 1,960 counterfactual labels and approximately matches alternatives seen per optimizer step. Another comparison fixes the number of scenes per optimizer step. The same-scene-count control uses exactly the same 40 scenes and nested windows per seed.

| Scenes × looks | Label count | Negative-outcome gain | Ordinary visual gain |
|---|---:|---:|---:|
| 490 × 4 | 1,960 | −0.00956 | −0.00035 |
| 196 × 10 | 1,960 | −0.00769 | −0.00016 |
| 40 × 49 | 1,960 | −0.01735 | −0.00022 |
| 40 × 4 | 160 | −0.04551 | −0.00041 |
| 40 × 10 | 400 | −0.03418 | −0.00069 |
| 490 × 49 | 24,010 | −0.02252 | +0.00012 |

There are 121, 48 and 10 negative-outcome scenes in the three equal-budget arms. With the same 40 scenes, 49 labels per scene improve the rare mean by 0.0282 nats over four labels. At a fixed budget, 490×4 and 196×10 both beat 40×49 in the four-seed average. Their ordering changes if the learner uses 32 scenes per update. The 490×49 arm at 32 scenes per update gets +0.00333 reward nats. Increasing dense-scene minibatch size changes the fit even though the teaching data stay the same. None of those averages establishes a release candidate on its own histories. Label counts exclude the shared work to prepare a scene.

A direct policy term uses the actual 49-way softmax and an unbiased finite-population estimator of the advantage of sampled actions. It did not produce a consistent joint gain at the same label budget. Adaptive 4-then-expand supervision sends 12–15 of its 26 dense slots to negative-outcome scenes versus 4–6 under random allocation. Over four seeds, rare gains are −0.01268 nats for adaptive expansion, −0.05233 for random expansion and −0.01585 for ten looks uniformly. Adaptive allocation recovers the loss from random concentration. Its advantage over uniform ten-look supervision is small and seed-sensitive.

Matching measured six-scene GPU query time instead of label count permits 490×4, 292×10 and 75×49. The rare means are −0.00956, −0.00764 and −0.02196 nats, respectively. Ordinary visual means are −0.000352, −0.000055 and −0.000110. That preserves the breadth trade-off after accounting for kernel batching. It excludes one prefix construction per scene from the price.

[Matched alternatives per optimizer step](run/regression.json) · [Matched scenes per optimizer step](run/regression_scene_batch.json) · [Matched measured GPU query budget](run/gpu_budget.json) · [Direct policy objective](run/policy_corrected.json) · [Adaptive allocation](run/adaptive.json)

## Four head updates and four look queries are separate knobs

Collect 728 sites on the same fixed gaze histories from 80 real training episodes. Start from one dense bootstrap and hold replay, scenes, minibatch sequence and score scales fixed within an optimizer-depth comparison. Evaluate the 4-, 16-, 52- and 208-step versions on the existing validation split. At the default learning rate and 4 looks, the rare changes relative to bootstrap are −0.00012, −0.00046, −0.00937 and −0.01430 nats. Dense reward with four visual labels gives −0.00011, +0.00282, −0.00480 and −0.00215. Its +0.00282 rare result comes with a visual loss. No 52- or 208-step candidate improves both metrics.

The validation-selected change from this sweep used all 49 reward labels, four visual labels, four optimizer steps and learning rate `5e-5`. At 0.8 learned gaze on own-history episodes, the rare gain versus the original is +0.0102 nats [−0.0045, +0.0316]. Its visual score delta is −0.00048 nats [−0.00142, +0.00044]. The default four-look, four-step candidate gets +0.0180 rare nats [−0.0071, +0.0493], with visual −0.00020 [−0.00127, +0.00088]. Neither clears the independent release test.

The earlier split-output and last-layer anchoring comparisons were confounded by a head loader that restored the normalizer but discarded the saved reward and visual target scales, 0.1364 and 0.01257 on the tested checkpoint. The first sparse-versus-dense online experiment initialized its own scales and retains its interpretation. Restoring the checkpoint scales lets the split readout gain +0.00546 rare nats on validation while losing 0.00011 visual nats. Every tested ridge leaves a rare deficit whenever improving the visual score. These comparisons remain below the joint gate after the correction.

[Matched update depth](run/live_val.json) · [Own-history check](run/live_closed.json) · [Scale-corrected components](run/components_val.json)

## Refit and calibration

Periodically refitting the small head on the pooled archive and new examples does not clear the same evaluation. Its three-seed aggregate on acquired histories is −0.000214 visual nats [−0.001177, +0.000777] and −0.000477 rare nats [−0.03407, +0.03281] relative to the original. One seed clears the visual bound and has a wide rare interval. The full-list reward KL term loses about 0.052 rare nats on validation relative to bootstrap. Changing both score multipliers to 2 on the four-step dense candidate improves the two validation measurements. On held-out acquired histories the calibrated variant gives +0.00562 rare nats [−0.02136, +0.04239] and −0.000149 visual nats [−0.001356, +0.001031]. None of the selection, consolidation or calibration candidates qualifies. [Refit sweep](run/refit_val.json) · [Selected method's pooled evaluation](run/refit_pooled.json) · [Calibration and seeded results](run/refit_closed.json)

## Separate costs of reward and vision teaching

On 104 feedback batches of six scenes with the same checkpoint and record, the median GPU time is 20.2 ms for 49 reward counterfactuals, 14.8 ms for four reward-only counterfactuals and 41.8 ms for four joint reward and visual counterfactuals. Reward teaching uses the sharp encoder, Mamba update and outcome head. Visual credit also requires the current-frame context write and a next-frame denoiser query. This benchmark prices branches on a frozen checkpoint with warm history. It excludes AP1's training work, prefix construction and place stores.

At the same branch shape, the reward-only path matches the reward part of the joint query to the asserted tolerance. Packing 49 in one batch changes numerical accumulation relative to the small batches. On six-scene jobs the median RMS difference in centered reward credit is 0.00095 nats and its 90th percentile is 0.01133. The one-scene batches have median centered RMS 0.01578. The denser fit uses one consistent tape for all look budgets. Weight decisions and timing apply to that tape rather than assuming bitwise equality across the optimized batch shapes. [Teacher measurements with branch-wise timings and parity](run/teacher_time.json)

### Reuse inside the teacher

On 16 matched six-scene inputs, ordinary joint supervision costs 41.1, 69.0 and 267.8 ms for 4, 10 and 49 windows. Sharing the physical source computation costs 49.1, 62.5 and 184.0 ms. This preserves the reward output exactly, while individual visual scores differ by up to 0.102 nats under bf16. Sharing this path is therefore unqualified despite the 31% speed-up at 49 windows.

All 49 reward scores plus four visual scores cost 61.1 ms when the visual path re-encodes the selected crops and repeats the Mamba update. Passing the already computed fovea activations and next beliefs lowers that to 47.0 ms. At the same batch shape, reuse satisfies the original paired parity check. Reusing features from the 49-wide batch in the four-window decoder changes the numerical labels. The median centered RMS is 0.00283 reward nats and 0.01121 visual nats. The latter is close to the fitted visual target scale, so the cross-shape variant needs a training comparison before it can replace the teacher. No AP1 pipeline cost or readiness is inferred from these small frozen-query timings. [Paired timing, parity and error measurements](run/shared_teacher.json)
