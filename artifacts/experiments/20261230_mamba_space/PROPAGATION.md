# Did the measurement enter the neural state, and did it persist?

In the first severe-drift panel for the direct continuation, withholding selected later measurements changed the public activation at the first affected step. By the final question it changed the vector between the earlier points by only about 2 mm on average. That does not tell us whether Mamba can use fresh geometry, or whether the contribution was lost with time.

Follow the previously selected [physical comparison protocol](../20261229_spatial_learning/BOUNDARY.md). The sensory probes and the 96 cases per instrument were fixed before any effects were measured. As an extension of that design, retain the whole response in time, without scoring the agent on these synthetic stimuli as though they were real observations. No optimization in this test.

Change the estimated registration of one earlier wall by ±25 cm across and along the observed surface. Only the comparison moments change. The measured motion, sensory film, two proposed dates, commands and outcomes remain fixed. A signed response closer to one in the appropriate direction compensates more of the perturbation. This is already a directional signal in the input. Test how it affects each model's field immediately after the exposure and after 1, 4, 16, 64, 128 and 256 additional steps, where available. Compare those later answers for exactly the same two earlier dates in the original axes. Unlike the question answered by a current-camera estimate, moving the observer cannot resolve this pair. Also record the relative change in post-percept neural activation. A zero-dose control must reproduce the original output. Interchange only the hidden input to the position projection, and check the original direction test on the matched cases.

Report each horizon with its available cases and compare with its own immediate response to remove selection by truncation. Include an analysis restricted to cases that have at least 128 steps of follow-up. Corrections to a false measurement can reasonably be forgotten or reversed by later true evidence. Measure the amount and direction of the response, then base any claim of *useful* updating on the separate, genuinely observed evidence in [HIDDEN](HIDDEN.md). Run original direct and combined states. Apply the same check to interesting new direct successes. Do not change thresholds based on effect sizes.

## Result of the controlled local disturbance

The same 73 mild and 78 severe trajectories had at least 128 further observations. The following values for that **fixed subset** are signed responses as a percentage of the injected registration change. For example 10% means the two opposed 25 cm changes to one measured surface produced a 5 cm difference in the inferred relationship of the same two dates. No surface in the simulated environment actually changed. This is a sensitivity check, not localization accuracy.

| Model, instrument | Across, immediate | One step later | 16 later | 128 later | Along, immediate |
|---|---:|---:|---:|---:|---:|
| [Direct, mild](pulse_study-direct_good.json) | 1.33% | 0.18% | 0.02% | 0.014% [−0.017,+0.044] | 0.06% |
| [Direct, severe](pulse_study-direct_poor.json) | 0.77% | 0.09% | 0.01% | −0.002% [−0.031,+0.025] | 0.007% |
| [Structured, mild](pulse_study-joint_good.json) | 12.40% | 10.92% | 5.51% | 2.50% [1.94,3.10] | 0.76% |
| [Structured, severe](pulse_study-joint_poor.json) | 9.58% | 8.73% | 4.43% | 2.36% [1.59,3.16] | 1.19% |

Changing only the comparison **does** perturb the state in the direct model. On the mild panel the size of the immediate activation difference is 4.20% of the intact activation norm, against 3.68% in the structured model. At 128 steps, relative differences of 0.50% and 0.47% remain. Yet the direct model's output no longer carries the perturbation in a reliable direction. Conversely, keeping Mamba's neural activations intact while letting the measured change reach the structured update reproduces essentially its entire effect. The measured part passing specifically through the change in Mamba's output at 128 steps was below 0.003 percentage points on both instruments.

The history contains many new, unperturbed comparisons. A sensor error may rightly be superseded. What this establishes is a difference in how the inputs reach the estimate, **not** that retaining every perturbation is desirable. The [natural cue removal](HIDDEN.md) is the separate test of beneficial use.

### Two newly developed worlds

The primary mild panel retained 73 walks with the full follow-up. The first three columns are the fraction of the injected registration error compensated in the correct direction.

| Model, instrument | At the measurement | One step later | 128 steps later | Relative change in neural activation at 128 |
|---|---:|---:|---:|---:|
| [Direct, mild](pulse_development-young_good.json) | 3.19% | 0.16% | 0.014% [−0.002,+0.030] | 0.28% |
| [Direct, severe](pulse_development-young_poor.json) | 1.57% | 0.07% | 0.008% [−0.009,+0.024] | 0.28% |
| [Structured, mild](pulse_development-youngjoint_good.json) | 8.06% | 7.64% | 3.05% [2.30,3.88] | 0.42% |
| [Structured, severe](pulse_development-youngjoint_poor.json) | 6.96% | 6.59% | 2.36% [1.53,3.33] | 0.45% |

The direct system initially distinguishes directions. On mild drift it responds at 3.19% across the wall [2.62,3.80] and 0.07% [0.03,0.12] along it. One step later about 95% of the mean response across the wall is gone, even though a component of the same model can passively retain 86% of an arbitrary matrix perturbation over 256 observations. A capability of the recurrence, changing the hidden state, and making the right directional correction over time are three different results.

The structured system retains the displacement response despite very similar changes to the public neural state. Holding the neural response at its original value and changing just the sensed comparison has almost the same effect, within 0.006 percentage points of the mean response under both sensors at the tested times through 128 steps. That is why this is strong evidence for a useful operation in the structured system and weak evidence that Mamba learned to perform it independently.
