# Can one body estimate govern both corrections?

The first [signed comparison](GAIN.md) is useful on a drifting odometer but harmful when the movement sensor is right. The [camera calibration](CALIBRATION.md) can estimate how uncertain the movement is without looking at a future observation. Combine them in a frozen-trajectory diagnostic.

Use only the same 96 calibration walks on TRAIN, and the scale already learned from their ordinary **movement** scores. No additional classifier. A prior estimate of the size of an unknown error is proportional to that scale. If a signed visual report of the gain has its own noise variance, the coefficient for its posterior mean is proportional to s/(s+c). Fit **one** positive ratio c, the visual slope and offset on the available relative recordings by minimizing squared travel discrepancy. There is no gain change until after one completed estimate. No decision threshold, no supplied sensor type, no supplied slip frequency. The visual comparison enters only after seeing the picture. Forecasts for the current step use the uncorrected measurement and the location learned up to the preceding picture.

Use the same 32-step response as the first test, with 1, 8 and 64 as sensitivity. Also select by **TRAIN** travel error among the four, reporting the selected one and all the others. Use the existing frozen scale tape from each DEV walk so this first diagnostic isolates the usefulness of this signal rather than changing the model generating it. Test against integrating alone, a constant scale and a foreign visual discrepancy. Keep the same clean five-point check. Compare which of these effects persists across both walk groups. If results warrant a real joint test, recalculate scale from the altered context and test finite sensor changes separately. Without that this is a diagnostic only. It is not a price quote or an AP1.6 recipe change.

## Controlled score and decision

The predeclared TRAIN choice was **one transition**. With this immediate comparison, the additional 72 walks gained 3.75 points [2.70, 4.77] under impairment and lost 0.41 points [0.04, 0.81] clean. The earlier 24 gained 4.73, costing 0.37. Only the optical correction is used here, with earlier forecasts tapped from the existing trajectory and without applying its landmark update. Eight steps gave a slightly larger address gain for drift on the 72 (+4.59) but lost more on precise movement. Longer intervals were worse on this simulation. The original 32-transition condition gained 2.47 [1.04, 3.86] and cost 2.18. The direction of the signal matters. On the 72-walk impaired condition the one-step signal beat another walk's by 4.14 points, but beat the constant uncertainty setting by only 0.23. Most of the benefit of the learned uncertainty was on clean movement.

The camera range networks were used on two devices. A tight CPU-to-GPU check failed on 0.98% of the values on the 24-walk sample. The median relative error between the devices was 0.0018%. I kept the rejected comparison and graded the same correction twice, using the original GPU points for the main grade and also measuring the effect of using the CPU points. [Both results](linked_gain.json) · [CPU script](link.py).

## Full integration check before running

Do a frozen-world **replay of the agent** rather than reading the scale factors from an existing file. Use the three coefficients already fitted using TRAIN on one step. Recompute the photometric discrepancy inside the world, after the observation arrives. Let it affect the distance traveled in this posterior only. Preserve the forecast with the raw current movement and earlier corrected pose. Retain measured motion in the field and in movement targets. Compare the unmodified calibrated filter to the signed correction with the filter active, to the same correction alone and to both disabled. Check changing the old appearances, good and impaired movement, same scores, temporal causality and a reset during a 256-step pass. Do not offer this to the agent if its gain was simply replacing the long-range correction already present. Check it against the 72 when there is a gain with no obvious loss on good inputs. Keep all control points and report every failed intervention.

The frozen-world [causality and reset test](optical_check.json) passed. With gain disabled inside the augmented routine, each of the 12 exported quantities matched the original in both sensor conditions with zero difference, including forecasts, stored points, variances and G1. [Null control](neutral_path.json)

On the first 24 walks, using its own intervening memory and confidence, the camera achieved 16.86% by counting, 20.73% with landmark correction, 21.55% with immediate visual calibration alone and 24.93% together. Relative to landmarks alone, immediate calibration added **4.20 points [2.41, 6.06]** under drift and cost 0.24 [−0.31, 0.75] on clean motion. This warrants the second panel. Against counting alone, return-weighted errors fell 2.12% and overall G1 by 0.62%. [Four routes](live_gain.json) · [Estimator](refine.py) · [Comparison](increment.py). Calibration here is used at evaluation of a frozen world. The short training study does not include this signed gain.

## On the other 72 walks

[Joint replays](live_gain72.json). All four conditions use the frozen camera and the same 7,489 old points. The sensor-integration and map-only results are reused exactly. The two optical cases recompute all current responses, future scores, location estimates, actions as observed, and later predictions. There is no auxiliary angular or policy inference.

| Available update | Useful old source with drift | Mean position error | Useful old source with precise input |
|---|---:|---:|---:|
| Integrate the measured increments | 16.77% | 1.962 m | 69.65% |
| Landmark revision | 20.34% | 1.443 m | 67.47% |
| Immediate visual travel correction | 20.52% | 1.614 m | 69.23% |
| Both | **25.18%** | **1.182 m** | 67.30% |

With drift the combination gained **8.41 points [7.14, 9.72]** against counting. The additional gain over landmark correction was 4.85 [3.70, 5.98]. On precise input it cost 2.35 [1.67, 3.17] relative to counting and 0.17 [−0.12, 0.47] relative to landmarks. Under drift, the combined score on returning features improved by 2.02% [1.42, 2.60] and G1 by 0.74% [0.66, 0.83] over counting. With precise input neither picture comparison against counting was resolved. Correcting the accumulated pose and calibrating the new step have separate value in this simulation.

The deployment limit is important. A real observer can apply the correction only after its image exists and the specified motion signal is available. This experiment used the posterior for future queries only. An autonomous actor cannot assume it knows the realized displacement before sending a command. A dream has no fresh physical comparison to license a correction. Using its own image as independent evidence would close the wrong loop.
