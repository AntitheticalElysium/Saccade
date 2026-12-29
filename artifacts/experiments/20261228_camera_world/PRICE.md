# Price of the learned-camera experiment

**Under thirteen hours on measured rates, with little margin.** The [owner candidate](../20261228_ap16_candidate/RESULTS.md#budget-on-the-owner-version) projects **12 h 41 min** with one calibration. The preceding measurement on the same compute configuration and earlier sensor draw was [12 h 38 min](#selected-timing). [Interactive schedule](clock.html). This is for a 25.6 million observation AP1.6 with three memory queries and learned RGB range, including uncertainty from earlier movements. It is a projection from short real-device runs. No full training was launched. The [separate 11 h 29–31 result](../20261228_maze_clock/RESULTS.md) uses the previous simulator geometry. It cannot be used as the price of the proposed camera.

[All charges](camera_cost.json) · [Calculator](budget.py) · [Input and implementation checks](GAZE.md) · [Restart](RESTORE.md)

| Training phase | Updates | Frames per update | First timing, seconds | Second timing, seconds |
|---|---:|---:|---:|---:|
| Before labeling | 768 | 1,024 | 1.189 | shared |
| Shadow learning | 1,732 | 1,024 | 1.305 | shared |
| Active, before the world's bootstrap | 2,500 | 1,024 | 1.562 | shared |
| Active short | 7,500 | 1,024 | 1.665 | 1.636 |
| Active long | 3,125 | 4,096 | 7.287 | 7.643 |

Updates include sensing, training, recurrent history, range and localization losses, three location reads, four spatial lookups, all write versions, due credit and optimizer. The calculation separately charges the measured full garbage collections, approximately 0.024 s per update averaged over all updates. The coverage reflects an eye qualifying for 80% of looks after the first checkpoint. Keeping it in shadow would remove much of the acquisition cost. A failed eye is not part of the saving.

Two sets of warmed *active* prices used 16 short and 8 long, then 32 short and 16 long timed updates. These include resets. In the second, both the walk selection and the order differ from the first. The first three rows are common to both estimates. They used the same computation before the final change to the order of the gradient reduction. The active rates use the [fixed-order implementation](lockstep.py). The earlier late-phase rates without that change are also preserved in the ledger. The timing tests used the physical camera from the first diagnostic fit and an existing candidate **forced on only to charge the expensive path**. The continuous training phase cannot assume that this eye or this calibration is eligible.

Other expenses in seconds include a [full visual monitor](monitor_scaled.json) at 60.89 and the [six-draw candidate and incumbent comparison](camera_release.json) at 152.38, both over 48 mazes, repeated ten times. The monitor uses the previous context pass to generate a movement summary. It gets no movement evidence from the future. A [perturbation of the second half](screen_check.json) moved no earlier score. No prior calibrated packet is available in the release test's 32 warm plus 32 scored steps. I added the original diagnostics, logging and save charge (1.37 s), *plus* a second camera save (0.50 s) at each checkpoint, and the [49-choice first fitting cost](trial_bootstrap.json) and startup once (43.32 s combined). This is 36.58 minutes beyond the training steps. I did not subtract supposed overlap. A fresh [stationary calibration](fit_cost.json) using 96 training worlds took a further 57.33 s inside a new process.

| Total on the laptop | First histories | Different histories |
|---|---:|---:|
| One stationary calibration | 12 h 29 min | 12 h 44 min |
| Refit at all ten checkpoints | 12 h 38 min | 12 h 53 min |
| 5% slower updates, one calibration | 13 h 05 min | 13 h 21 min |
| 5% slower updates, all ten | 13 h 14 min | 13 h 29 min |

These are two schedules on one RTX 3060 Laptop GPU. They are not an interval on completion time. The compiled device cache was warm. The reset-cycle stress sample below includes more timing variation. No restart, a different thermal environment, missing files or competing GPU jobs were priced. With all ten calibrations the slower of these first two observations has room for only **0.98%** slower updates. The latest result on turning calibration on during continued learning should decide whether repeated fitting is useful. The extra signed travel experiment, a separate frozen judge, scientific interventions and AW1 are not in this projection.

The [active observer](scaled_live.py) holds the scores issued by the previous completed interval. Its gain is passed as an input both to graph forward and to the matching derivative. The [independent short](holdout_short.json) and [long](holdout_long.json) samples used the final fixed-order protection and no optional retained projection. The peak in the full bootstrap was 4.39 GiB allocated. Reserved device memory can be higher. The script uses the controller's ordinary settings for work counting. For short observations label teaching starts at a different point to measure its various phases without consuming 25.6 million frames.

## Reviewer navigation

- [Staged components](../20261227_ap16_mazes/PLAN.md) and [original fast options](../20261228_maze_clock/INTEGRATION.md) describe the tested parent.
- [Tiered input boundary](stream_rgb.py), [sensing](local.py), [time and filing](session.py), [revision at publication](chronology.py) and [the learner orchestration](end_check.py) show what changes for an inferred camera.
- [Reproducible active camera](lockstep.py) is the selected **benchmark** entry. For example, after the dependencies in [the guide](GUIDE.md), `camera_trial lockstep blocks holdout rapid long` reproduces the long sample in a clean output folder. The package refuses to overwrite an existing block report. Use `camera_trial lockstep replay first rapid` and then `camera_trial lockstep replay resume rapid` for the restart test. The training package remains unchanged.
- Neither the borrowed head nor the analytical test calibration may be copied as a trained component into a new run. They are present only for price and wiring. Use the current world's own fitted weights. Retain the source identity, learner state and release procedure when incorporating the changes.

## Further stress test, specified after the two initial estimates

The 72-game confidence result does not establish the price of long training. The timing samples cover whole lives, but a maze has 1,001 observations and four of the long updates span 1,024. This shifts the point of reset by 23 steps after those four updates. A short sample could miss relatively dense parts of the map's history. The different streams already showed a nontrivial 7.287 versus 7.643 s long-update variation.

Use 52 long updates (four warm and 48 scored) under a different permutation of training episodes outside the first joint fit. That advances the boundary through a complete range of phases. It is a longer stress of memory use and timing, charged at the active cadence with the ordered derivative. Leave all samples and gradients in place. Measure a less expensive garbage-collection schedule separately if the active memory reaches a stable plateau. Preserve the original forecast rather than selecting its fastest observed sample. Compute the break-even long-update duration, including the calibration, so the full run can be judged against a useful rate early on.

After comparing the continuations I would leave the *extra confidence scaling* in shadow while retaining learned location and all ordinary updates from the start. Exercise that schedule in the wider timing study, still collecting the motion score. Use an independent permutation for both 40 short (eight warm) and 52 long (four warm), and keep the previous two active-scale timings as separate scenarios. This test varies both exposure and policy of applying the confidence scale, so no difference is attributable to the scale alone. The learned eye remains active in the price test. As before its release has to be earned in use.

## Last margin check

The target is tight enough that seemingly minor host work matters. In the instrumented version a full Python collection every eight updates cost about six minutes at this training exposure. In the long stage alone, retaining the down projection during backward costs an additional 0.30 GiB, comparable to the peak of the short stage without retention. Try both changes on the same longer sequence and ordered derivatives. Collect young objects every eight updates and all generations every 64. Retain projections **only** in the long stage. Compare the same end-of-step terms, heads, number of measured reuses, peak allocation and steady memory. The purpose is to find margin. Do not use fewer observations, fewer checks or a different learning schedule. This remains optional unless it clears a pressure test and the same restart checks.

### Result across a complete cycle of reset phases

With the scalar tracked in shadow, a different training order and the complete ordered camera computation, the warmed rates were **1.668 s** for 32 short samples and **7.692 s** for 48 long samples. The first, second and third thirds of the long sample averaged 7.632, 7.795 and 7.649 s. The 48 long samples span twelve groups of four. Each group shifts the reset by 23 observations. The first four warm-up steps are excluded. Max allocation on this long run was 3.99 GiB. Timed updates include the cadence of active gaze and credit, with 832 labels by the end. [Full short sample](wide_short.json) · [Full long sample](wide_long.json)

Including host collection, this stress price is **12 h 50 min 53 s** with one stationary fit and **12 h 59 min 29 s** with ten. That leaves 9 min 7 s or 31 s respectively. With a 5% slowdown in training those totals are 13 h 28 min and 13 h 36 min. One fit is my best estimate for the current design. Treat the full 13 hours as occupied. Neither projection should be used as an assurance of finishing by a deadline.

The [calculator](clock.html) includes this additional check as Reset cycle. Its editable rates include collection so they can be compared with logs. It uses the unrounded underlying rates until edited. Its [automated check](verify_clock.mjs) compares all presets at zero, one and ten fits, with and without 5% additional training time, to the independent Python ledger and verifies the computed break-even point.

## Selected timing

**I would take this final combination.** Two changes provided extra margin on exactly the same trajectories as the reset-cycle test. I retained the MLP's output projection during recomputation only at the longer length, where more device memory was available. I left the short stage's projection alone. I also collected newer Python objects every eight updates and all generations every 64, instead of a full collection every eight. The calculation credits these changes only in the two late stages that were tested, keeping all other charges in the earlier budget. The two effects were not separately estimated on this longer timing sample.

| Repeated on the same data | Before, including collection | After, including collection | Peak allocated after |
|---|---:|---:|---:|
| Short, 40 updates including 8 warm | 1.6920 s | 1.6715 s | 4.28 GiB |
| Long, 52 updates including 4 warm | 7.7161 s | 7.5085 s | 4.29 GiB |

The logged frame, position and optical losses, the gradient norms and controller counters were equal for **all 92 corresponding updates**. The cache was actually reused 3,328 times. After updates, the high-water amount still held over all four quarters of the long test stayed at 0.7205 GiB. The same short analysis stayed at 0.7560 GiB. The larger peak fits the earlier warm-up allocation. A [second recovery test](economy_recovery_rapid.json) with the selected implementation passed, including both 256-step updates after loading, all 15 groups, the gaze trace and its log. This is a reproducibility result on the tested trajectory, not a promise of bit identity on every device.

The estimated saving from those differences is another **13 min 22 s**. The resulting training component is 43,199 s. Together with 2,195 s for checks and overhead and one 57 s fit, it gives **12 h 37 min 31 s**, leaving 22 min 29 s. With ten fits it is **12 h 46 min 07 s**. Training 5% slower gives 13 h 14 min with one fit. The measured long-step timings vary with device and history. I would still reserve all thirteen hours and monitor actual rates. Using a single fit and the measured short rate, the break-even long update averages about 7.94 s including routine collection. Do not shorten exposure, waive a gate or cut the camera to force a target.

[Short reproduction](test_margin_short.json) · [Long reproduction](test_margin_long.json) · [Timing and memory code](margin.py) · [Ledger](margin_cost.json) · [Arithmetic](margin_budget.py) · [Implementation and recovery](economy.py). The [offline calculator](clock.html) includes the earlier rates and selects the slower of this and the last sensor measurement by default.

### How much margin is real?

I also divided each warmed timing sample into four consecutive equal parts. I then charged the **slowest** observed quarter separately in every phase, including garbage collection, without assuming the five worst blocks had occurred together. Charging only the two slower late phases that way gives **12 h 47 min 34 s**. Charging all five at their slowest observed quarter gives **12 h 52 min 07 s**. A sustained slowdown of 3.12% over the whole training component erases the margin of the central estimate. These are arithmetic scenarios, not confidence intervals. A 12-step block of long updates cannot certify the behavior of a GPU at hour twelve. [Script](exposure.py) · [All rates](exposure.json)

The [real 16-stream rehearsal](../20261228_ap16_candidate/full_panel.json) independently measured 100.0 s for the first release and 153.0 s with the incumbent. The two central long updates, after loading and before checkpoint work, took 7.29 and 7.68 s. I retain the much wider timing sample for the projection. The additional one-minute allowance is for the confidence fit. Post-training diagnostics, including extracting and fitting the signed response and running the long-return judge, are outside that allowance.

### Confirmation on the final instrument

Changing the disturbance generator and testing another set of histories gave [1.681 s per short update and 7.545 per long one](../20261228_ap16_candidate/priced.json), with collection. The ordered kernels and the long-only retained projections are unchanged. The two highest-cost phases were remeasured. The shared earlier rates, checks, cold fit allowance and extra confidence fit are common to the two projections.

The two resulting estimates on the retained setup are 12 h 37 min 31 s and **12 h 40 min 33 s**. I selected the slower as specified. The new budget would be exhausted by a sustained 2.69% slowdown or by a 7.918 s average on the long steps with all else equal. The [interactive calculator](clock.html) includes both settings and the earlier reference trials. No 25.6 million frame job ran as part of the clock study.
