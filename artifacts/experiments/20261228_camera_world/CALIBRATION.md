# Separate the information question from joint development

The first pilot's [native movement score](movement_info.json) separates the two instruments well on 24 known walks. A measurement can be useful even if the whole agent fails to learn its use, and an untrained auxiliary controller can hide a problem in the main path. Test the following **before** assuming a new movement network, a diagnostic label or more AP1 updates are necessary.

## One scalar readout on the frozen learner

- Keep the first joint camera checkpoint, including its original range and movement heads. Use the movement distribution already computed by the scored training pass. In the test only the **previous completed** segment's information can change the current movement variance. Do not run any additional forward pass inside a trial, and never use the current picture to place a forecast.
- On 96 other TRAIN walks outside the original 512, disturb the relative movement in the same way as in the [pilot](PILOT.md). Balance eight amplitudes between zero and 7% to avoid turning the estimate into a clean/dirty detector. Generate each full instrumental record once. Preserve the original privately for the measurement. Read only the three local displacement channels, actions, instruction, outcomes and RGB. All fitting of this readout ends before we evaluate a DEV walk.
- Let the variance of the step be its current assumed diagonal scale times one nonnegative number. Its likelihood on the original local increment has a statistic **mean squared normalized error per coordinate**. Compute its mean over each completed packet. No definite map or global track is needed, and there is no ground-truth pose or depth loss here. Estimate the expected statistic from the movement head's own residuals on this packet. Apply that estimate subsequently. An assumption is that a camera and body have some persistent reliability over adjoining packets. Do not guess the heading correction or supply the severity at deployment. The first packet, without this evidence, stays at the original multiplier. Preserve physical resets.
- Use the same nine features as [DELAY](DELAY.md). Fit a log-linear scale with the Gaussian log score, weak ridge (.001 on standardized features), bounded by the range of the existing readout. One factor multiplies the incremental step uncertainty in each of three rounds. Check against the optimum **constant** scale, estimated with the same likelihood, applied at the same time. This is an experimental test of where the gradient should go. If it works, the question remains whether the normal training process can learn it and whether it belongs in the agent. Growth with an extra calibration stage does not count as the same clock.
- Replay the same developmental walks using the previous scoring procedure. Require a gain over integration in drift, at most five points of harm with the accurate sensor, and no 5% harm on G1. Check old appearance, the constant, the original read and the estimated variance as a function of time. A gain against the original alone could be global recalibration. If promising, carry the model frozen to the other 72 walks, the intermediate levels and a sensor that switches without warning. This is development evidence, not a new sealed split. As elsewhere, scores from the training-time denoising path cannot establish performance in a closed-loop dream or on a rover.

The motivation is to **use an error that is already paid for** to estimate the trust placed in future input. The simple score is a local reference. Distance-dependent errors can remain correlated, and an unexpected force may induce a real movement different from the command. Neither issue is solved by statistical discrimination.

## Calibration inputs

The calibration file contains 1,440 fully completed blocks from 96 separate TRAIN walks. The best constant on that objective is 0.8432. For the eight amplitudes, the in-sample geometric means of the fitted multiplier range from 0.011 at zero added noise through 1.16 at 5% to 3.65 at 7%. This table is descriptive of training and gives no verdict on use at a return. The [same 256-step check](scaled_check.json) passes for the method. [Fitter](scale.py) · [Episode identities and estimates](noise_read.json).

## Results

**On the first 24 walks it passed the two address checks.** The movement correction added 3.87 points [2.23, 5.59] when the readings drifted and cost 2.16 [0.69, 4.04] when they were precise. Compared with using the best constant, it recovered 11.36 points [7.37, 15.33] on clean movement. Its further 0.41 points on impaired signals were unresolved [−0.88, 1.61]. The calibration mainly learns when to leave a good measurement alone. [Paired comparisons](within.json) · [All scores](pilotscaled_scores.json)

![Conditioning movement confidence before asking the store](confidence.png)

The same frozen model and coefficients then scored the other 72 DEV walks. These walks were outside the 24 used to choose this experiment. They were used in earlier work on the optics. There are 7,489 returns to independently identified old samples. Intervals below resample mazes. They do not include variation between training seeds.

| Relative movement | Count | With calibration and correction | Difference in points | Returning-cell error change |
|---|---:|---:|---:|---:|
| Drifting | 16.77% | 20.34% | +3.57 [2.44, 4.67] | −1.43% [−2.02, −0.86] |
| Accurate | 69.65% | 67.47% | −2.18 [−3.00, −1.48] | −0.02% [−0.14, 0.11] |

The primary address score concerns the most recent physically corresponding sample, before seeing the returning view. For **any** eligible older sample, the impaired result rose from 34.7% to 43.6%. Anchored drift fell from 1.962 m to 1.443 m. Average G1 fell by 0.36% [0.29, 0.43]. On accurate movement it was approximately unchanged. Shifting the old colors did not resolve a cost in the primary address measure, +0.01 [−0.56, 0.60] for correct appearance, though position error rose by 6.7 cm when shifted. The model can still use shape and occupancy. This does not establish object recognition from color.

**Still fallible.** The most discrepant stalled walk also drove the scalar to its maximum, 148 times the normal variance. That episode remains in all the 24-walk results. Precision at an individual location and calibration of the posterior are separate questions. In particular, the 2.45-radius diagnostic covered only 43.6% in drift on the 72. [Response to the unusual walk](EVENT.md) · [Contours](coverage.json)

[Direct grade](pilotcue72_scores.json) · [Alternate paired summary](pilotcue72_held.json) · [Runner](cross.py) · [Independent summary](transport.py). An evaluation process received a termination signal after writing the count control. It had a host-memory peak of 2.7 GB under a 10 GB scope. The cause was not determined. I reused the completed control and restarted the incomplete comparisons. Only completed files count.
