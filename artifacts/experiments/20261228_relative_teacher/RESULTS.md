# What can teach Saccade without position or depth labels?

[Plan](PLAN.md) · [Input boundary](sensors.py) · [Actual training](trial.py) · [Measurement](evidence.py) · [Parent camera](../20261228_camera_world/DESIGN.md)

**Practical choice.** Give AP1.6 the simulator’s relative steps as a teaching instrument. The agent operates on its own corrupted signal and learns depth from visible changes. With no such readings, recorded commands and a justified left–right symmetry improved correct placement from 22.42% to 28.05%. With commanded translation and a simulated noisy turn instead, it reached 33.22%. [Turn test](#through-the-actual-world-from-the-same-command-checkpoint)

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

## Can the body measurement disappear entirely?

In the second world, I replaced the private teacher and deployment input by the starting move derived from **executed commands only**. The prior was fitted earlier on 96 of the same training maps by using RGB to predict neighboring views, keeping the movement for the next image independent of that image. The second stage saw no true motion, camera pose or range. It still had recorded commands, rewards and instructions. It learned for [1,024 updates](command.json). The [scale](command_likelihood.json) and [travel adjustment](command_slope.json) were trained on its own substitute instrument.

| Test | Integrate the commands | Correct the estimate | Effect in points | Corrected with a different map |
|---|---:|---:|---:|---:|
| [First 24](command-native.json) | 19.31% | 20.00% | +0.69 [0.12, 1.35] | 18.98% |
| [Other 72](command-native72.json) | 21.99% | 22.42% | +0.43 [0.07, 0.80] | 22.07% |

The literal placement and G1 checks pass. On the other 72 the incremental useful signal is small. Mean G1 fell just 0.020%, the returning-cell change of −0.068% [−0.152, +0.012] spans zero and the test against a foreign map is unresolved at +0.35 points [−0.01, +0.72]. Any useful earlier sample landed in the right cell 40.70% of the time compared to 39.66% counting alone.

The command model does not have an independent metric unit. For a concrete error in metres I used **one factor, 1.10828**, from the earlier command fit's MONITOR scoring only. It never entered learning or spatial recall. On the 72 other walks measured drift was 4.11 → 4.06 m with that factor or 4.57 → 4.54 assuming one unit already equals one metre. Even the more favorable reading is far from the odometer case. The address fractions above need no factor. The same model can estimate a distance in camera units quite well yet lack a reliable account of actual travel. This is particularly important at a blocked command.

## Does predictability of a command mislead the confidence estimate?

A repeatable command prior is predictable without knowing whether a wheel actually moved. The calibrated model assigned its native command tape a median multiplier on movement variance of **0.0223** in the 72-maze panel. That is strong trust. The extra perturbations can teach the model to restore its usual stream. This does not ensure the stream itself accurately reports the body.

I held weights and observations fixed. The **base** condition leaves the trained camera variance alone. The **adjusted** condition applies the post-fit scalar. The optical correction changes only the estimated travel distance. Both versions can use earlier landmarks.

| Scale and visual correction | First 24, placement | Other 72, placement | Other 72, drift |
|---|---:|---:|---:|
| No correction | 19.31% | 21.99% | 4.109 m |
| Adjusted, landmarks | 20.08% | 22.45% | 4.064 m |
| Adjusted, both | 20.00% | 22.42% | 4.063 m |
| Base, landmarks | **20.98%** | **23.10%** | **3.955 m** |
| Base, both | 19.27% | 22.22% | 3.965 m |
| Base, both with an unrelated map | 17.15% | 21.35% | 4.220 m |

The adjustment suppressed part of the camera's useful response. Removing it reduced drift by 10.9 cm [8.1, 13.5] in the landmark-only case. The corresponding placement effect of +0.65 points [−0.12, +1.42] is uncertain. Adding the signed travel correction to unadjusted landmarks instead **cost** 0.88 points [0.04, 1.70], although G1 improved by 0.025%. The best placement result still added just 1.11 points [0.16, 2.06] over counting. These readings favor physical movement evidence over trying to tune this particular correction to resolve a major disagreement. This part is exploratory and uses the same models and development panels as above.

[First 24](doubt.json) · [Other 72](doubt72.json) · [Procedure](doubt.py). Run that script with `replay first` and `replay second` on device, then `score first` and `score second` on CPU.

## The larger obstacle without an instrument is turning

I first changed the **scorer**. The agent got nothing new. I used the same learned depths, fixed the initial pose and converted the nominal units once, then replaced either the lateral and forward increments, the turns, or all three numbers with what really happened. Reconstructing the unmodified path reproduced every original baseline hit in both cohorts.

| Component made exact only for scoring | First 24 | Other 72 | Other 72, drift |
|---|---:|---:|---:|
| Neither | 19.31% | 21.99% | 4.11 m |
| Translation | 23.38% | 25.69% | 3.84 m |
| Turn | **43.95%** | **43.56%** | 2.19 m |
| Both | 69.21% | 70.30% | <0.001 m |

In the 72 further walks the yaw substitution recovered 21.56 [19.07, 24.07] points and the translation substitution 3.70 [2.50, 4.95]. The components interact. A wrong heading rotates *all* subsequent steps, including perfectly measured ones, and a perfect path still leaves errors from estimating range. The largest source of failure depends on instrumentation. Under the [strong drifting physical instrument](../20261228_camera_world/DRIFT.md) the changing scale of travel was particularly damaging. Treating a recorded command as a body measurement instead introduced a much larger uncertainty in rotations. [Calculation](physical.py) · [Measurements](physical.json)

I then tried a control structure that needs no new labels. For a left–right symmetric body, average the displacement estimated from the original commands and the one estimated after mirroring every command and reflecting the result back. This is a constraint on the command response, not a claim that a maze itself is symmetrical. The general idea of exploiting symmetries of actions and observations has precedent in [van der Pol et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/2be5f9c2e3620eb73c2972d7552b6cb5-Abstract.html). The specific choice of averaging frozen motion estimates is ours.

[Testing the same transformation](reflection.py) on the previous three short optical fits gave a useful warning. The 64-step heading error of the command prior dropped from 3.73° to 3.13° across 96 walks. Its position error over the whole recording fell 35.1 cm [23.0, 46.8]. Reflecting the inputs of the video-only estimator made no reliable difference to 64-step heading (29.28° → 29.16°), and the joint image-pair plus command estimator barely changed its 64-step position error (1.255 → 1.253 m). These are retrospective measurements with the [previous scoring convention](../20261228_sensed_place/RESULTS.md). [All three](reflection.json)

## Through the actual world, from the same command checkpoint

I kept the camera, world and calibration weights frozen. First, I averaged the command responses with their mirrored equivalents. Second, separately, I kept the original commanded translation and supplied a simulated observation of the turn. The latter had independent per-step noise plus a fixed bias per journey. Each contributed 5° RMS after 1,000 steps, a combined design value of 7.07°. These are synthetic assumptions. No input reported absolute heading. This is one fixed perturbation per walk.

| Input to the frozen command world | First 24, corrected | Other 72, integrate | Other 72, corrected | Mean error after correction, other 72 |
|---|---:|---:|---:|---:|
| Original command prior | 20.00% | 21.99% | 22.42% | 4.06 m |
| Prior with mirror symmetry | 27.62% | 27.67% | 28.05% | 3.74 m |
| Commanded translation plus noisy turn | 30.18% | 32.54% | 33.22% | 2.31 m |

- The symmetric prior gave +5.63 points [3.25, 7.98] with the same map correction applied to both, and reduced returning-cell error by 0.45% [0.11, 0.80]. In the geometry-only decomposition, reflecting the angular component alone recovered 5.41 points. Reflecting translation alone recovered 0.28. The exact masks, range outputs and before-view timing were unchanged.
- A noisy relative turn raised placement by +10.80 points [8.40, 13.18] and reduced the returning-cell error by 0.89% [0.50, 1.28]. Mean unsigned **wrapped** heading error at the last observation was 29.8° for the original command prior, 21.6° for the reflected prior and 5.3° for the simulated turn sensor. A smaller one-step error compounds across the walk.
- The new priors carried most of the improvement. With reflection, adding visual correction over integration gained another 0.39 points [−0.08, 0.85]. With a noisy turn the additional gain was 0.68 [0.27, 1.09]. We should not credit those motion gains to improved memory reasoning.
- The camera and moment memory can be learned without a physical position label, but successful command execution and metric scale are distinct problems. If all we have are commands in this symmetric simulator I would try the reflected prior. It is a property of this body and command space. A damaged rover can violate the symmetry. For a rover, a timestamped measurement of **relative rotation** would be a particularly valuable anchor to validate, alongside a translational sensor. The maze is planar, the camera is fixed to that body, and a full six-axis test would be separate.

[24 measured](heading.json) · [72 measured](heading72.json) · [Movement control and measurements](heading.py). Run `dry first` and `dry second` on CPU for the decomposition, `replay first` and `replay second` on device for the frozen-world checks, then the corresponding `report` calls on CPU. The geometric replay recomputes the hits of the unaltered baseline before any new comparison. [Path data](paths.py) use the recorded posterior positions sampled every five steps for inspection. All means and rates above use the original full observations.

## How to reproduce the teacher studies

The two learner runs were isolated from the AP1 training package. Both used 16-bit mixed precision, the shared kernel workspace and ordered derivatives. The earlier accurate teacher had the same learning budget, but different derivative ordering, a recovered training process and a separate calibration subset. Treat across-learner comparisons as practical references. The interventions with or without the correction and with irrelevant location evidence compare the *same* trained weights.

The experiment uses the original research noise tapes, in which the number of simulated errors prepared could depend on the full chunk. No within-maze test changes the underlying action or motion sequence across the competing corrections. Scores use a fixed trajectory and no added training noise, so this does not misalign the comparative tests. The [new candidate](../20261228_ap16_candidate/RESULTS.md#final-sensor-boundary) also fixes future-input changes in how training disturbances are sampled.

- Use the developer checkout with the inputs in [the optical study](../20261228_sensed_place/HOW.md) and [the camera study](../20261228_camera_world/GUIDE.md). Before device work use `sensors.py` and `recording.py` on CPU. `verify_results.py` reads just tracked code and results after both fits.
- Use the same isolated device wrapper as the camera study with the executable `../20261228_relative_teacher/trial.py` for this folder. For each of `odometer` and `command` run the arguments `train NAME` then `calibrate NAME`. It refuses to overwrite a completed checkpoint. Next run `trial.py estimate NAME` on CPU.
- On the device run `replay NAME first own` and `replay NAME second own`, then, on CPU, `evidence.py NAME-native-24 NAME-native-72`. The odometer also gets both replay calls with `external` instead of `own`, then `evidence.py odometer-external-24 odometer-external-72`. Results are kept per replay. Only a previously unseen destination should be used for a fresh fit.
- The important distinction is whether a physical observation is available *at decision time*. The optical pretraining derives a command-based prior from preceding commands. A comparison using the current view can help the next evaluation but cannot be fed back into the same prior. No observation-only movie supplies a control signal without another source of information.
