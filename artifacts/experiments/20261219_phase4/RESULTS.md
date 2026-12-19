# Phase 4 • what should the eye ask, and what should it learn?

19 December 2026. The [protocol](PLAN.md) and [decision rules](LOCK.md) preceded grading. The [supplement](SUPPLEMENT.md) separates follow-up diagnostics from those decisions. See [methods and reproduction](METHODS.md) and the [independent Sword investigation](SWORD.md). No change to the canonical model.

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
