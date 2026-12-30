# Did a new comparison directly consult a past view of a missing object?

The fully trained-for-this-study active estimate shows a weak late improvement, but the much smaller subset where the sensor never proposed an earlier camera showing either object has a different sign. Those roughly 70 episodes per panel need not be representative. Do an exploratory **within episode** control on the two preselected severe panels for which the dense geometric signals will be available. Include mild as a descriptive transfer test. No fitting. This is a follow-up to seeing the results in [REPEAT](REPEAT.md), not a new candidate architecture or a new test of the original decision.

After disappearance, and only until the last question in each distinct gap, suppress updates to the persistent spatial coefficients that compare the current view with **a stored camera that saw either of the now missing objects**. Never alter the originating sensory records. Keep the actual post-observation activations, learning, comparison values and all other evidence constant. Recompute all subsequent geometric corrections against the altered field. Compare final distance error when every such comparison is prevented, versus allowing all of them and versus holding. Match the native field and verify the unaltered trajectory.

Removing observations may matter simply because it removes updates. Among gaps with both kinds available, remove the same number of comparisons from each category separately. Use as many as can be paired one to one. Pick the nearest unused delay on the log scale with time of observation as a tie-breaker. For each gap visit the smaller set in time order, using target-associated views first if equal. Score all eligible gaps with cases counted by walk, and with an original-ray as well as object-center reading. Do not infer that the agent recognizes objects or understands what was removed. A sighting is a property of the evaluator's mask. The geometric sensor may only be using the adjacent wall. This tests a route through geometric updates alone, not the general Mamba memory. Never allow the labels to tell the agent which views to seek.

## Results

[Severe DEV](revisit_development-youngjoint_dev_poor.json) · [Severe first repeat](revisit_development-youngjoint_probe_poor.json) · [Mild DEV](revisit_development-youngjoint_dev_good.json) · [Computation](revisit30.py). Every removed comparison had a possible count-matched alternative elsewhere during that gap. A comparison can contribute to more than one question. Counts below are per case with walk resampling.

| Panel | Gaps with earlier target views proposed | Suppressed comparisons | Error change from **keeping** these updates vs suppressing them |
|---|---:|---:|---:|
| Severe DEV | 1,312 of 1,387 | 16,582 | +0.04 [−0.18,+0.27] cm |
| Severe repeat | 1,306 of 1,376 | 17,397 | +0.26 [+0.05,+0.49] cm |
| Mild DEV | 1,282 of 1,387 | 15,099 | −0.02 [−0.11,+0.05] cm |

On the first severe set, the apparent gain during absence was still 2.29 [0.53,4.03] cm **after** suppressing every one of those geometric updates. The corresponding improvement in the first repeat was unresolved at 0.58 [−1.28,+2.32] cm. The comparison against withholding the other measurements was unresolved in all three panels. Simply reconsulting old target-containing cameras through these updates does not account for the initial promising result. Nor did withholding those comparisons make improvement reliable. This is the reason to avoid interpreting the difference in means in the two naturally occurring subsets as a causal effect of revisiting a particular type of evidence.
