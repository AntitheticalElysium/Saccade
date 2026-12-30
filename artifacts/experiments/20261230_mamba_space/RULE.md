# Is the small recurrence successful just because it started fresh?

A direct control for the distinction raised by the user. Mamba's recurrent dynamics and the spatial update are qualitatively different. The earlier [geometry experiments](../20261228_geometry_belief/RESULTS.md#3-is-a-cue-based-on-appearance-the-right-cue-for-geometric-error) compared a protected neural trace with an external trace and varied the time code. They also changed calibration, observation model, schedule or discount. The [positive learner](../20261229_spatial_learning/DEVELOPMENT.md) gives us a much smaller comparison in which we can change exactly one mathematical operation, then let the learner adapt.

At the start, each estimate is zero. Each comparison offers a learned 2D quantity z and a gain g, along with k, the change from one observation date to the other in the fixed time code. Let H denote the spatial state, comprising 48 coefficients. This is an estimate of errors in the measured trajectory. The actual camera reports live in the ordinary store. Two reports are accepted simultaneously. Use the previous reference implementation with the time spectrum in the keys.

* **Reference.** Update by adding the sum of (z − g Hk) kᵀ. A second measurement about an already constrained relation can retract the part the earlier estimate would have predicted.
* **Sum.** Remove the subtraction. Add the sum of z kᵀ to the same previous H. Proposals remain gated and can still be negative, but the amount written cannot depend on the response to this question. This is an outer-product association with perfect retention. It is deliberately simple and does not simulate all the capabilities of a multi-layer Mamba.
* **Last step.** Form H from only the latest two proposals. This is identical to the other updates when H is zero. The interval uncertainty is unaffected. It separates actual accumulation from unusually informative last observations.
* **Unbound.** Keep all of the timing information and the exact recurrence, but average the two observations' learned quantities and gains among valid measurements before pairing them with their two keys. The two views cannot say different things about their two dates, though the gain still retracts each predicted response separately.

Train from the original two seeds, 1381 and 2227, on the same 1,800 updates using precisely the same local sensor input, clip, loss on relative movement, time metric, exposure, computation of uncertainty and optimizer as the preceding control. Use ordinary limited credit for all variants. Require the reference to reproduce the earlier numerical training trace and final weights before accepting the contrast. Also intervene at test without re-fitting so a task-specific initialization story can be separated from actual learned reliance on the operation.

Judge on all 96 old DEV worlds. Primary questions are error in the relation to the observer at lag 256, physical placement and error between two hidden locations under severe and mild movement. Include the accurate sensor. Use the same 256-step times and denominator as the previous AP1.6 trial, full 1,001 samples. The measurements here are for the structural controls only. No map access, network outputs or teacher labels beyond the original controlled relative-movement target in these fits. Do not attribute an effect to a particular ingredient if the change disappears after fitting. If summation succeeds as well as the reference, test access to dates and signed evidence first. If it fails, test what makes a signed correction to a stored estimate available to Mamba. These are tests of what computation is useful, not proof of a fundamental limit.

## Results

[Every fit and intervention](rules.json) · [Computation](rule30.py) · [First](rule_train_1381.json) and [second](rule_train_2227.json) training receipts. Both unchanged controls reproduced the earlier weights and all logged training values exactly. Equal trainable heads, clock metric, number and order of optimizer steps, exposures and starts. All impaired estimates below average the two runs inside each walk first.

| Re-fitted update | Mild error, 256 steps | Mild placement | Severe error, 256 steps | Severe placement |
|---|---:|---:|---:|---:|
| Integrating the raw instrument | 44.9 cm | 44.86% | 132.6 cm | 17.99% |
| Keep only the last update | 41.3 cm | 50.05% | 126.2 cm | 20.85% |
| Add without retracting | 37.2 cm | 48.96% | 117.1 cm | 19.62% |
| Use the same proposal on the two dates | 31.3 cm | 53.81% | 110.1 cm | 22.85% |
| Original correction to the predicted relation | 30.8 cm | 54.42% | 106.9 cm | 22.75% |

There are three lessons.

1. The most recent observation already compares two **earlier** reports to the arriving one. Supplying the relevant time directions and that single observation gives a real gain without persistent spatial corrections. That last-observation result is the right lower bar for claiming the recurrence has done something.
2. It is better to keep some corrections across views. Removing persistence and retraining costs 10.49 [9.28,11.80] cm and 19.23 [16.76,21.85] cm respectively at 256 steps. But simply summing can make sources compete. Suppressing the subtraction after fitting the normal rule costs 21.95 cm in mild drift and 54.65 cm in severe. Re-fitting compensates for much of that, leaving 6.37 [5.28,7.59] and 10.18 [8.32,12.11] cm. In that learned comparison the placement cost of simple summation is 5.46 [4.11,6.85] and 3.13 [2.14,4.14] points. The answer thus depends on the update during use, even at identical initialization.
3. Distinguishing the two proposals is less important here. Averaging them within a step still gives each date a specific direction to update, and the state can still change its mind selectively. This contrasts with averaging the encoded comparisons and withholding the explicit time directions. The difference in mild placement is −0.61 [−1.57,+0.34] points, severe +0.11 [−0.78,+1.06]. At 256 steps on severe motion, the average proposal still costs 3.17 [2.05,4.34] cm. These are not equivalence tests.

The reference's greater correction has a small cost in accurate conditions. Last-observation-only scored 99.85% there vs 98.77% for the original. A distribution with only accurate movement rewards doing nothing. These measurements cannot infer that a trained neural recurrence is incapable of discovering a related operation, or that general belief has to live elsewhere.

## What exactly is different even at identical initialization?

Consider one measured relation at a time. Let d be the difference of its two date codes in the same weighted coordinates, and let U be the current two by 24 state in those coordinates. The input network supplies the strength g and an estimate z that already includes that strength. The actual rank-one update and its action on a question k are

    U'   = U + (z − g U d) dᵀ
    U' k = U k + (z − g U d) (dᵀ k).

If k is orthogonal to d, its answer is unchanged by that measurement. If z equals g times what the agent already predicted, nothing is added. For a repeated, normalized d, and z = g times a fixed target, the response along d moves a fraction g toward the target on each observation. Plain addition accumulates the same report again, even if it already agrees. The actual computation uses two proposals together. Nearby dates may share a component, so selectivity is not perfect. No argument here says an old report is true or that the rule knows the identity of an object.

A single SISO Mamba head has a shared, input-dependent attenuation of its matrix and incoming terms based on its current and immediately preceding inputs. It has no identical subtraction of the current answer *at the selected date pair* in that one layer. Earlier layers can inform a later write, so this distinction in operations does not prove an impossibility. The six-mixer experiments show that several ordinary layers do learn useful integration. The issue is how much of the storage, addressing, correction and readout they have to learn while also doing other jobs. The small rule makes a particular calculation economical and gives displacement error a direct route to its weights. It is a prior about which changes should interact. Sharing a per-world experience log is compatible with either organization.
