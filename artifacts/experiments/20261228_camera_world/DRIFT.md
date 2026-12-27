# When a return lands on the wrong cell

The same 72-walk summary compares **the newest prior sample that could have helped** against counting. How much do we lose because the estimated ray distance is wrong and how much is path drift? Reconstruct the old source and the viewpoint in one coordinate system. Replace distance or relative motion for scoring only. Keep every observation, latent and estimated distance in its original cohort. Do not fit on positions or give the corrections to the trained world. This tests the geometry of possible evidence, not the model that would develop under different sensors.

The first result points at drift. The next diagnostic is all eight combinations of the three disturbances already in the simulation. Preserve the exact random innovations when removing a component. Compare with the unperturbed quantities and check source alignment against the original rolling counter at both extremes. Use held-out old surfaces and two range conditions. Report both the direct rescue from removing one component and the average marginal loss over all orders. The fraction of failure attributed to an error depends on what other errors are present. These measurements concern only this sensor and movement distribution.

## What the 72 other walks say

For the newest eligible old sample, 16.77% reached the right place when counting movement with a learned distance estimate. Giving every source its exact distance would raise that to 18.47% (+1.70 points). Giving the camera the correct relative path while continuing to infer distances would raise it to 69.65% (+52.88). Both together are 99.96% by construction. The same biases can be present at both ends of a journey, so replacing just one endpoint can even lower the score. The comparison supplies ideal data to the **scorer**, never to the agent. It does not measure how training the observer on a better range instrument would affect pose correction.

| Remove one simulated impairment | Gain when the other two remain | Average gain across all orders |
|---|---:|---:|
| Bias in distance changing over stretches of travel | +8.92 [7.13, 10.67] | +24.18 [22.71, 25.65] |
| Independent translational error per step | +2.07 [0.89, 3.27] | +11.67 [10.56, 12.77] |
| Turn error | +2.84 [1.52, 4.19] | +17.02 [15.62, 18.42] |

Here the middle column removes just the indicated impairment while retaining both others. The right column averages its removal in all six orders. The latter shares add to 52.88 points apart from rounding. The 24 earlier walks agree that the largest loss is the slow bias. There is little reason to extrapolate its magnitude from this simulation to specific real hardware. The simulation changes wheel travel measurement, not the texture of the floor or the actual physical response of the robot.

[Geometry analysis](address_limits.py) · [72 walks](pilotcue72_addresses.json) · [24 walks](pilotscaled_addresses.json) · [Components and paired comparisons](sources.py) · [72](pilotcue72_drift.json) · [24](pilotscaled_drift.json)
