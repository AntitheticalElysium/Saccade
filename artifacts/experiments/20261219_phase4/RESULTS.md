# Phase 4 • what should the eye ask, and what should it learn?

19 December 2026. The [protocol](PLAN.md) and [decision rules](LOCK.md) preceded grading. The [supplement](SUPPLEMENT.md) separates follow-up diagnostics from those decisions. See [methods and reproduction](METHODS.md) and the [independent Sword investigation](SWORD.md). No change to the canonical model.

**Decision.** Keep the currently qualified eye and immediate predictive objective. A dedicated query and delayed credit both failed the admission tests. The strongest new result is a change at the recipient. Keeping the spatial read on physical tokens and withholding its duplicate contribution to the nine fine tokens preserved the scene exactly and reduced generated fine-token MSE by 2.25% on ordinary scenes and 1.83% on returns. This is an exploratory result in the frozen Phase 3 system. [Details](#generating-the-entire-next-percept) · [Design](DECISION.md) · [Conditioning audit](CONDITIONING.md)

## Before looking

**No dedicated eye query earned a place.** I gave a matched integrated look head a learned request into the completed transition archive, with null answers available. The alternative already had the pre-look world features including time, position, belief and a place read. Both learned the same visual and joint outcome credit, with all 49 alternatives available at training time. At test there are 224,371 scored alternatives. The archive is from the earlier diagnostic and has been inspected before.

The following are changes in expected log score in nats. Positive favors the eye with its own request. Intervals resample games, conditional on the three fits. The primary decision had to beat the independent matched model and the same eye with the extra connection disabled.

| Panel | Games / moments | Extra query vs matched | Same eye, correct vs denied | Same eye, correct vs wrong contents |
|---|---:|---:|---:|---:|
| Visual, ordinary | 1,009 / 1,009 | −.000073 [−.000133, −.000015] | −.000045 [−.000086, −.000005] | +.000005 [−.000020, +.000030] |
| Joint outcome, ordinary | 1,009 / 1,009 | −.000558 [−.001271, +.000064] | +.000302 [−.000198, +.000809] | −.000317 [−.001892, +.000768] |
| Changed reward | 1,009 / 2,071 | +.00258 [−.00179, +.00706] | +.00397 [+.00219, +.00593] | −.00027 [−.00162, +.00110] |
| Continuation on deaths | 672 / 672 | −.00073 [−.01079, +.00665] | +.00507 [+.00281, +.00810] | +.00180 [+.00055, +.00304] |
| Visual on revisits | 1,001 / 1,001 | −.000083 [−.000195, +.000054] | −.000056 [−.000112, −.000002] | +.000023 [−.000040, +.000123] |

The ordinary visual cost is small relative to the .0002 margin. Its sign varies across fits. The advantage criterion fails regardless. Against published v3521, visual score fell .000413 [−.000589, −.000242]. The separately refitted reference also trails v3521. Keep the published eye as the reference. [Scores and individual fits](query.json) · [Learning curves](fits.json) · [Probabilities](policies.npz)

### Why an off switch can mislead

Disabling access changed the favorite window on 31.2% of ordinary scenes. Keeping attention weights but rotating legal earlier values changed it on 8.5%. The apparent death benefit of correct versus scrambled contents was +.000001, −.000040 and +.005434 in the three independent fits. Only one fit drove it. Sensitivity to pairing is a different question from whether the additional machinery earns a benefit.

As a further diagnostic I replaced the projected response by its mean on the **validation** games. All scenes now receive the same vector. Compared to this constant, dynamic access gained .000031 [−.000032, +.000096] on vision and lost .00121 [−.00386, +.00031] on ordinary joint outcomes. On changed rewards it lost .00602 [−.00871, −.00351] and on deaths .00295 [−.00709, −.00016]. These are exploratory, with the same fit uncertainty. The mean can act like a bias. A gain over turning the pathway off alone is insufficient evidence for useful recall. [Checks](specific.json)

## What v3521 chose in new worlds

There are 115,200 factual actions in 96 fresh persistent worlds. For every clear returning cell with more than eight frames of absence and an eligible previous view, check the **last** moment the cell was in view. Count whether the actual sharp window covered it then. Multiple cells can share an earlier frame. The uniform reference integrates all 49 placements on that same scene. Pair by world. The following rows overlap.

| Returning cell | Cases | Learned | Uniform | Difference in points, 95% interval |
|---|---:|---:|---:|---:|
| All | 179,638 | 7.13% | 7.86% | −0.73 [−0.99, −0.47] |
| Earlier life | 52,775 | 6.41% | 7.54% | −1.14 [−1.70, −0.56] |
| Previously witnessed change | 13,540 | 7.38% | 8.48% | −1.10 [−1.62, −0.51] |
| Earlier view in low light | 63,814 | 5.65% | 7.70% | −2.05 [−2.46, −1.64] |
| Earlier view obstructed by creature or arrow | 2,932 | 24.42% | 8.01% | +16.41 [+13.62, +19.17] |

This is consistent with the outcome-trained eye favoring threats. A creature covering a place may be the important part of that view, even if its presence makes the observation less useful for remembering the ground. The last chance to look is defined retrospectively. It is neither the only opportunity nor a target the eye should be told about. [Counts](opportunities.json) · [Per world](opportunities_by_world.json)

## Does it improve later prediction?

The first scoring pass deliberately preserved Phase 3's observation pipeline. The conditioning audit below prompted a repeat. A positive error reduction favors the first look in the comparison. The intervals here are two-sided 97.5% by world. There are 847 cases, twelve interventions and two physical draws per intervention, with a separate sharp prediction. There were no duplicate-choice pairs. The maximum absolute repeat discrepancy across scores was 0.000000954.

| First pass using Phase 3 timing | Cases | Alternative MSE | Reduction from the learned choice over a disjoint sharp look |
|---|---:|---:|---:|
| Ordinary scenes after 9–128 steps | 288 | .019937 | +.000086 [−.000035, +.000338] |
| Ordinary returning cell, pooled | 183 | .023616 | +.000016 [−.000080, +.000110] |
| Same-life return | 96 | .022503 | −.000034 [−.000188, +.000075] |
| Cross-life return | 87 | .024922 | +.000071 [−.000022, +.000217] |
| Previously witnessed change, enriched | 96 | .030266 | −.007267 [−.028231, +.000124] |

**Neither primary passed.** Both changed sign across independent draws. Removing one influential world left a mean ordinary gain as small as .0000002. The separately enriched change result is dominated by a single furnace. In world 330 the furnace was in the earlier view at frame 270, in slot 61, and returned at frame 307, in slot 62. Both learned draws missed it and both matched alternative draws got it. Transferring just the other arm's stored evidence transferred the success. Without that world the enriched loss difference shrinks to .00026. The place had already been seen sharply earlier in its previous visits. This is a timing-sensitive revision failure, not evidence the agent had never seen the furnace.

**What forcing a look can do.** When told exactly which ground cell would return, the target-aware look reduced local latent error by .000320 [.000054, .000597] across the 183 returns. Both draws favor the intervention. The mean benefits a minority of cases. Seventy-four improved and 109 got worse. Blurring both looks retained a .000238 advantage. The additional effect of genuine detail over a blur at that target was .000076 [−.000295, +.000332]. On the 96 enriched changes the forced gain was .01015, dropping to .00324 without world 330. That same furnace had fooled the learned policy. Forced acquisition does not count towards the gate.

The prior observation received 26.4% mean read weight at the returning slot. 81.4% of returning cells had shifted on screen. Holding the gaze history fixed after acquisition and substituting just the other spatial write accounted for .000012 of the .000016 small and unresolved local advantage. The residual through the sensory and belief branch was .000004. None of these ordinary causal estimates separated from zero. Across ordinary later-life moments the full-frame effect was −.0000015 [−.0000074, +.0000063].

**Could the eye have anticipated the useful choice?** With only pre-look features and the two candidates a held-out linear ranker gained .000024 [−.000002, +.000056] over a coin on returns and lost .000036 [−.000134, +.000024] on generic delayed prediction. On the privileged pair it failed too. The latter reversed sign between the two draws. This is a test of a signal with limited examples, not a bound on all possible learners. The pre-look reconstruction reproduced 835 of 847 sampled choices from the stored features and uniforms.

**The feedback loop.** Changing the earlier sharp look led to at least one later different choice in 11 of 96 eight-step replays with the same random uniforms. The mean change in probability distribution was .0030 in total variation. Denying the trained Mamba read throughout the prefix changed the favorite in 5/96, removing only earlier lives in 3/96, and zeroing the entire belief in 21/96. These are interventions on the available interface. A repaired Phase 3 reader could change the answer. Treat them as baselines for retesting.

[Paired branches](paired.npz) · [Summary](delayed.json) · [Influence of individual worlds](leverage.json) · [Pre-look diagnostic](before.json) · [Feedback](loop.json)

## Repeat using AP1's actual conditioning

**The decision holds.** The [timing audit](CONDITIONING.md) found a step-size mismatch in the inherited Phase 2/3 context, while the noise amplitude was correct. I re-acquired all four groups with canonical timing and repeated the evaluations. All 847 intervention times, targets, laws and locations match. The sampled learned look differed 81 times. This did not involve changing the trained Phase 3 reader. Both measurements use that experimental reader, even in the corrected replay. Neither is a retraining of AP1.

| Corrected context | MSE under alternative | Reduction under chosen look | 97.5% interval |
|---|---:|---:|---:|
| Whole frame 9–128 steps later | .019907 | −.000015 | [−.000052, +.000011] |
| Returning cell | .023406 | +.000078 | [−.000090, +.000380] |
| Earlier look forced onto returning cell | .023429 | +.000596 | [+.000076, +.001437] |

The two ordinary return draws disagree on the sign. Of the .000078 mean local gain, .000076 followed the transferred spatial evidence. The forced look reduced MSE by 2.54% on average, with 74 improvements and 109 losses. The benefit of sharp detail over retaining the same location in blurred form was .000304 [−.000242, +.001024]. With forced blurred looks on both sides, targeting still gained .000334 [+.000092, +.000656]. These interventions have different references and do not add up algebraically. Importantly, the forced sharp look cost .02122 nats per channel on later sharp prediction [−.03135, −.01319]. A change in the coarse representation can help with spatial prediction while making a future glimpse harder to predict.

On ordinary returns the pre-look ranker beat a coin by .000065 [+.000003, +.000176] on the second protocol. It did not resolve a benefit over simply keeping v3521's choice, +.000026 [−.000003, +.000063]. It was given two specific locations on trials selected for a future return. Training it against the forced choice set performed worse than the coin. This is a possible signal to retest after memory improves. [Features test](canonical/before.json) · [Sensitivity](rank_audit.json)

On the free-look replay a changed crop changed at least one of the next eight sampled fixations in 12/96 worlds. Mean total variation was .00298. The effect on joint outcome score was +.00227 [−.00013, +.00517], against +.00261 [+.00032, +.00542] with fixed later looks. These intervals do not test the difference between the two effects. Denying the Mamba read changed the top choice at 1/96 points, denying earlier lives only at 3/96, and removing the entire prior at 20/96. The corresponding mean distribution changes were .00345, .00381 and .10066. The eye has a path for belief to affect its decision.

The broader [coverage census](canonical/opportunities.json) agreed across both encodings. A [whole previous visit](canonical/visits.json) means the uninterrupted same-life run before the absence. For 179,638 returning cells the learned policy looked at the cell at least once in 49.47% of cases versus 61.00% for independent uniform looks, −11.53 points [−12.25, −10.87]. This is a coverage comparison with an analytic uniform reference, without changing physical actions or outcomes.

![Where the eye looked](coverage.png)

[Corrected per-draw results](canonical/paired.npz) · [Full estimates](canonical/delayed.json) · [Leverage](canonical/leverage.json) · [Feedback](canonical/loop.json) · [My recommendation](DECISION.md)

## Where the sharp prediction cost enters

On the same 183 ordinary returns, hold the factual belief and history fixed. Change only the last available spatial write. A hit instead of a miss cost .02085 nats per color channel [−.02943, −.01343] with a fresh draw of source noise. Transferring only the hit's location marker in the retrieval key changed the score by +.00062 [−.00187, +.00314]. Transferring only the hit's projected value cost .01588 [−.02270, −.01011]. Per-pixel mean error and fine-token MSE both rose. The log-scale prediction was identical. These are interventions, not a unique additive decomposition. [All combinations](canonical/detail.json)

In [the store](../../../saccade/model.py#L865) the projected glimpse is added to the peripheral value at the covered cells. A read then sends that combined estimate to the coarse tokens and copies the estimates for the nine covered locations into the fine tokens as well. [Phase 3's reader optimization](../20261218_memory_in_belief/train.py#L138) directly scored the periphery. There was no comparable pressure on that reader to produce the right message for the fine tokens. This made a recipient-specific intervention worth testing.

Blocking only direct injection into the nine fine tokens reduced the forced hit-minus-miss penalty to .01369 nats [−.02103, −.00789]. The targeting penalty can therefore also reach the patch through the physical computation. More importantly, withholding that direct message improved the **absolute** scores in both arms, by .158 and .151 nats respectively. This prompted the [natural-tape check](TRANSFER.md) below.

### No forced looks in the store

Keep the actual acquired history, run both arms with identical randomness and change only what the **current** fine tokens receive. Also turn off target-step spatial memory entirely to measure how much it helps physical prediction. [Per-world data](canonical/transfer.npz) · [Estimates and paired intervals](canonical/transfer.json)

| Panel | Cases | Improvement in teacher log score, 95% interval | Fine-token MSE reduction | Pixel MSE reduction |
|---|---:|---:|---:|---:|
| Ordinary, uniform probe | 480 | +.1046 [.0880, .1218] | 7.05% | 3.46% |
| Ordinary returns | 183 | +.1523 [.1182, .1905] | 6.77% | 3.03% |
| Changed returns | 96 | +.1078 [.0706, .1489] | 6.02% | 2.02% |
| Later life | 88 | +.1065 [.0619, .1593] | 5.39% | 2.65% |

**The periphery and lighting draws matched bit for bit for all 1,694 paired draws.** On ordinary returns the selective switch kept returning-cell MSE at .01787 versus .15650 with the target-step read completely off. That is an 88.6% reduction from using place information for the coarse prediction. For the teacher's fine score, removing target memory entirely remained slightly better on ordinary returns (NLL 2.2269 versus 2.2352 when the coarse tokens kept memory, 2.3875 with both). These are conditional assessments at 7/8 signal on the actual coarse scene. Holding the coarse input close to the true scene can hide the benefit of generating that scene correctly.

### Generating the entire next percept

Use a new pair of noise draws. Generate the coarse scene with four steps, choose the same external probe location in both branches, then draw the fine region in four steps conditioned on the model's own scene. Intervene only on the direct message to fine tokens. The two arms share the generated scene. All physical outputs also remained equal throughout fine generation.

| Factual prefix | Fine-token MSE reduction | Paired absolute reduction, 95% interval | Pixel energy score reduction | Raw pixel MSE reduction |
|---|---:|---:|---:|---:|
| Ordinary | 2.25% | .000198 [.000144, .000247] | 5.07% | 0.55% |
| Return | 1.83% | .000192 [.000081, .000293] | 5.64% | 0.58% |
| Changed return | 0.88% | .000102 [−.000138, .000281] | 4.03% | −0.84% |
| Later life | 2.27% | .000229 [.000127, .000327] | 4.85% | 0.51% |

No raw pixel MSE difference resolves. Pixel energy scores improve in all groups, with absolute improvements on ordinary scenes of .001390 [.001200, .001588] and returns of .001771 [.001447, .002100]. This score measures distance to the observation while accounting for distance between independent draws. Pixel spread rose 3.6% and 4.4% respectively. The result does not depend on making the samples more alike. [Full samples, paired metrics](canonical/draw.npz) · [Intervals](canonical/draw.json)

**Recommendation.** Test physical-only injection as the first reference on new worlds. It keeps the stored fine information, the actual sensory update to Mamba, and attention from the fine tokens to the informed scene. It removes only a duplicate message at the point of use. Test a separately learned interface for the fine recipient only if it beats that reference. These results identify a causal problem for this frozen Phase 3 recipient. They cannot distinguish a generally inappropriate connection from a decoder trained with a different memory distribution. They do not measure autonomous multi-step returns or final eye qualification. No model or canonical configuration changed.
