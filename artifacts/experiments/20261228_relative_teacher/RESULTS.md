# What can teach Saccade without position or depth labels?

[Plan](PLAN.md) · [Input boundary](sensors.py) · [Actual training](trial.py) · [Measurement](evidence.py) · [Parent camera](../20261228_camera_world/DESIGN.md)

**A plausible drifting odometer was enough to teach useful corrections. It did not match an accurate instrument on the hardest test.** The early joint world learned both distance and three spatial estimates alongside the rest of its ordinary AP1 work. Here Mamba is the judge. No previously trained recurrent pose estimator and no expert actions were provided. All conditions receive the ordinary executed actions, instruction, RGB, rewards and status signals in the maze. The control-only condition also uses a short motion model trained solely by comparing images and recorded actions, before world training.

## Replacing the private teacher

The **external** score is a comparison on the same impaired or precise movement measurements in test, whatever the agent used while learning. First fit a world with reasonable odometry as the sole motion record. Give its student a further corrupted copy as before. At evaluation compare the same model with straight integration, its own spatial evidence and a foreign map. Compare to the earlier reliable-instrument world as a reference. The relative starting frame is arbitrary. Never feed absolute position, the fourth image channel, depth, object IDs or the scoring masks to the agent.

| Evaluation | Walks | Integrating motion | With the visual corrections | Effect in points | With a better training instrument |
|---|---:|---:|---:|---:|---:|
| Strong drift | 24 | 17.15% | 22.85% | +5.70 [3.75, 7.45] | 24.56% |
| Strong drift | 72 | 16.70% | 22.11% | +5.41 [4.33, 6.51] | 25.05% |
| Accurate | 24 | 69.41% | 67.50% | −1.91 [−2.79, −1.01] | 67.82% |
| Accurate | 72 | 69.94% | 67.71% | −2.23 [−2.87, −1.61] | 67.65% |

In the other 72 walks the joint learner's mean position error dropped from 1.962 to 1.322 m, its average G1 fell 0.45% [0.40, 0.50] and the error on returning cells fell 1.04% [0.59, 1.49]. These effects are under strong drift, against integrating its own steps in the **same** model. A foreign map cost 4.30 [2.83, 5.77] points. Comparing with the better teacher, the new learner lost 2.94 [2.08, 3.87] points under drift, outside the two-point tolerance. It was essentially level with the better teacher under accurate motion. Lower G1 across these two models is not evidence for better pictures because the latent space itself was learned separately. The same caution applies to comparing the different training programs in AP1.6's stop rule.

[First 24](odometer-external.json) · [Other 72](odometer-external72.json) · [Teacher history](odometer.json) · [Movement likelihood](odometer_likelihood.json) · [Optical response](odometer_slope.json)

## Evidence available at the time

All 512 TRAIN walks use an odometer with 2% gain changes at 20 m, local 2% noise and yaw noise of 1° per 100 m integrated in quadrature. The data represent a simulated instrument, constructed by perturbing recorded movements. They are not a real rover measurement. Relative error averaged 18.2 cm over 50 steps and 91.6 cm over 1,000. The private teacher is already drifting. The noisy copy used by the rest of the learner is distorted from this instrument. At no point does the learner recover access to the perfect signal. [Measurement](recording.json)

In the command case all 96 earlier optical-fit trajectories were inside the same 512 TRAIN walks. The first learner predicts a movement from the last eight executed commands. It was trained using the same physical view comparison as the range learner. The second stage takes just the commands to construct each prior. A command issued at the current moment cannot explain the image just observed. Replacing the later commands from step 437 onward changed no inferred displacement through observation 437. The prior reads no image at runtime. [Boundary test](sensors.json) · [Optical training](../20261228_sensed_place/fit.py)

The strong disturbance and the clean test are interventions, not a survey of how often sensors fail. Each trained world is a single fit. The two sizes of maze appear equally often on each panel. The intervals resample whole mazes. These are DEV observations that have informed earlier tests. The 96 used for the small confidence and optical calibration come from TRAIN and overlap the world training trajectories. The confidence calculation sees the extra disturbance only as a target in those training fits.

## Use the same quality of instrument in training and deployment

Instead of the clean/strong-drift stress pair, give the learned world a previously unseen odometer trace of the same moderate quality used for its teacher. No additional drift was imposed during this test. Neither this condition nor the command experiment gets to select a gain on the development mazes.

| Cohort | Count | Both corrections | Other maze for localization | Mean error before → after |
|---|---:|---:|---:|---:|
| [First 24](odometer-native.json) | 35.80% | 40.90% | 38.13% | 0.807 → 0.645 m |
| [Other 72](odometer-native72.json) | 36.43% | 40.85% | 37.43% | 0.691 → 0.522 m |

On the 72, that is +4.42 points [3.51, 5.32] over integrating the recorded instrument and +3.42 points [2.34, 4.58] over using another maze for spatial correction. At least one eligible remembered sample landed in the correct cell on 68.46% of these returns, versus 62.45% for straight integration. G1 fell 0.14% [0.12, 0.17] and the returning-cell loss fell 0.49% [0.27, 0.73]. An erroneous movement record can teach a useful optical and memory response when the agent learns to undo *additional* disturbances. This does not mean it can recognize an arbitrary shared systematic error in all its sensors.

The first result script requested the wrong local file prefix and printed a repeated list rather than converting one interval to percent. I corrected only those lookups and display units in the analysis and reread the unchanged replay arrays.
