# One movement in AP1's temporal attention

**Keep native AP1 with ridge.** The spatial model learned to redirect attention. Its images almost never obeyed an independent motion intervention. It missed the [prespecified 15-step test](PLAN.md) and raised held-out rollout error. The inference correction remains a useful positive control for what a generator could achieve given a displacement. It still leaves the choice of path unresolved.

![Agreement and paired motion interventions](comparison.png)

## What ran

Two pairs started from the existing four-store ridge continuations, seeds 73034 and 94673. Within each pair I copied the same world, motion predictor and eye. Both seeds share earlier pretraining. These are bounded adaptations, with fresh optimizers, a schedule clock straddling AP1's short-to-long transition and new training streams. Each continuation updated all trainable world parameters, including the denoiser, 256 times at 16 × 64 steps and 24 times at 16 × 256. This is 360,448 observations per arm, 1.41% of the AP1 frame budget. No extra steering loss, screen shift table, oracle action outcome or correction trained the spatial arm.

- Native keeps AP1's time-only rotary attention. Both trainable arms update an identical separate movement predictor on sensed changes, using detached preceding perception, lighting and command. Its prediction never contributes a gradient to either world. The five categorical prototypes are the ones fitted to this motion sensor. Their within-prototype residual is zero here.
- Spatial keeps 16 faster temporal frequencies and replaces the other 16 pairs in both temporal attention layers with the last 16 phases of the existing frozen learned location and camera code. The periphery and each glimpse token carry their own sighting phases, and non-geographic tokens carry zero spatial phase. A single sensed or sampled displacement advances the location for attention, ridge read and the later committed write. No branch revises the chosen path after drawing.
- Correction uses the **continued native weights**, with the earlier [visual component replacement](../20261212_shared_dream_motion/RESULTS.md) inside each physical sampler pass. I refitted the 17 coefficients on 160 TRAIN episodes and selected temperature on 48 separate TRAIN episodes per seed. It replaces the estimated aligned component in the provisional clean prediction with the one for the committed move. It adds no world gradient. It uses the discrete sensory support available here.
- Episode/time rows, final stream state, saved random generator states and place sighting histories matched inside each training pair. Both served the same version-65 eye at 80% with uniform exploration and trained the candidate to version 153. As the underlying world features diverged the actual training looks agreed on 66.0% and 67.6% of frames. This is an end-to-end comparison with adaptive training looks. Predictions in the shared dream comparisons use exactly paired looks. No new eye head was published into either continuation.

[Training implementation](train.py) · [Rotations](spatial.py) · [Stream and gradient parity](run/parity.json) · [Timing and matching receipts](run/cost.json) · [Real-episode joins](run/panel_check.json).

## Shared sampled paths

32 ordinary DEV, 16 higher-load DEV and 16 high-load monitor episodes. Each seed and each episode provide three tested paths. Each method in turn samples its own moves from its generated percepts and the recorded commands. Followers replay that driver's movements, gaze and sampled reward and termination. All three use matched diffusion noise. The two different encoders have separately refitted TRAIN-only terrain readers. The driving eye is the same version-65 snapshot used in training, now at 100%. Each trajectory gets one diffusion draw per seed, shared across drivers as well. The 384 comparisons are clustered into **64 games** for paired 95% intervals (6,000 resamples).

The primary endpoint integrates two visual displacement readouts, one from peripheral tokens and one from terrain logits. Both must arrive at the committed ridge address. The readouts share visual information and can make mistakes. On real recorded frames the two together attain 84.4% and 76.6% endpoint accuracy at 15 and 32. Those values are a calibration check, not a fixed upper bound for simpler generated scenes. A third check compares decoded images to actual game pixels.

| Shared sampled movements | Native | Spatial | Correction | Spatial minus native, points | Correction minus native, points |
|---|---:|---:|---:|---:|---:|
| 15 steps | 79.43% | 79.95% | 83.33% | +0.52 [−2.34, +3.65] | +3.91 [+1.04, +8.07] |
| 32 steps | 61.46% | 58.59% | 75.00% | −2.86 [−8.59, +2.86] | +13.54 [+8.33, +19.27] |
| No camera error through 15 | 78.65% | 79.69% | 82.81% | +1.04 [−1.56, +3.91] | +4.17 [+1.04, +8.33] |
| No camera error through 32 | 60.42% | 58.59% | 74.48% | −1.82 [−7.29, +3.91] | +14.06 [+8.85, +20.05] |

At 15, spatial minus native was +1.04 and 0.00 points by seed. At 32 it was −1.04 and −4.69. Restricting to paths still running through the scored step gives +0.53 and −3.33 points. At 32 on ordinary, higher-load DEV and high-load monitor separately the differences were −6.77, −3.12 and +5.21 points. None of those cohort intervals exclude zero. Previously observed terrain returning after more than eight steps was classified correctly on 87.15%, 85.36% and 87.35% of scored cells through step 32. The spatial loss here was 1.79 points [0.40, 3.46].

**Which model chose the path matters.** At step 32, spatial beat native by 15.62 points on spatial-led paths and trailed by 11.72 points on native-led paths and by 12.50 on correction-led paths. Native and correction chose identical displacement sequences in 120 of 128 paths. Averaging just native and spatial drivers gives spatial +1.95 points [−0.39, +5.08] at 15 and +1.95 [−3.52, +7.42] at 32. One cannot infer that spatial always hurts internal agreement. The consistent finding is that it failed to establish reliable control.

| Each model leads its own path | Native | Spatial | Correction |
|---|---:|---:|---:|
| Camera and address agree at 15 | 80.47% | 82.81% | 83.59% |
| Camera and address agree at 32 | 66.41% | 66.41% | 75.00% |
| Address equals real game at 15 | 75.00% | 78.13% | 75.00% |
| Address equals real game at 32 | 43.75% | 40.63% | 43.75% |
| Visual endpoint equals real game at 32 | 37.50% | 39.06% | 35.94% |

With their own dynamics, the spatial-minus-native camera agreement changes were +2.34 [−0.78, +6.25] points and 0.00 [−7.03, +6.25]. At 32 the correction improved internal agreement by 8.59 [3.12, 14.84] points. Its address matched the recorded endpoint just as often as native. The full-image error including diverged paths changed by +19.3% [+7.9, +34.9] for spatial and +1.1% [−0.5, +3.1] for correction. On 13,666 held-out real transitions per checkpoint the motion predictors assign an average 99.65–99.70% probability to the real step. Agreement of each independent sampled step with the recording over 32-step dreams is 91.63%, 92.09% and 91.77%. Generated and real game states can diverge, so replay mismatch alone cannot identify an invalid dream.

[Complete paired estimates](run/results.json) · [Scorer](stats.py) · [Calibration against the earlier 512 trajectories](run/judge_check.json) · [Rollouts](dreams.py).

## A stronger test of whether motion controls the scene

From the previous development screen, 48 disjoint DEV games each have two realized moves and two blocks. With the history, key and noise fixed, ask for the real movement and the alternative movement observed for that same key elsewhere in TRAIN. The contrary case may be physically impossible. This measures obedience to the displacement, independently of whether that displacement should be selected. The confidence check requires both readouts to agree, with best matching error at most 80% of the runner-up in each. Counts pool two continuations of the same 192 sites.

| Confident outcomes out of 384 | Native | Spatial | Correction |
|---|---:|---:|---:|
| Factual instruction | 353 | 354 | 353 |
| Opposite instruction, both inputs | 10 | 8 | 371 |
| Opposite scene cue alone | 4 | 4 | 366 |
| Opposite bank address alone | 10 | 7 | 10 |
| Both factual and opposite correct on the same example | 2 | **0** | 346 |

With the confidence filter removed and **only** the peripheral readout required, both instructions were correct in 9, 9 and 371 cases. Spatial's confident paired count went 1 → 3 → 0 over updates 0, 128 and 280. Its factual image error went from 8.6% above native at insertion to 2.0% above at 128, then 2.54% [−3.76%, +11.83%] above at the end. The world adapted without learning strong counterfactual dependence. The sample does not establish what would happen in a complete from-scratch run.

**Post-screen check.** I replayed the spatial model at fixed memory address and varied only the scene cue. In the first temporal layer, the first denoising pass assigned the shifted source cell 1.32% of total attention under a stay instruction and 4.88% under move. Attention to the same screen cell fell from 7.93% to 3.02%. These averages include all permitted keys in the denominator, all four heads and common interior map queries. This redirection remained visible on the last pass. Earlier, renormalizing only over the previous map gave 4.57% → 16.61% for shifted sources. The incoming signal genuinely changes where the model reads.

With only the scene cue inverted, the clean estimates from passes 1–4 followed it on 8, 10, 11 and 11 of 384 examples by peripheral registration. Changing the bank address too gave 14, 18, 19 and 20. The independent trace reproduced the final registered movements exactly. This rules out a strong early response being washed out late. It leaves open which features or parallel paths dominate the physical estimate. The trace needed a corrected broadcast over the common interior and a 1e−6 numerical tolerance for the sampler's final multiply and add. Neither change touched a model or a primary outcome.

**Natural disagreement check.** Native and spatial first proposed different moves on 43 of 128 runs, from 31 games. When native led, the two camera readouts saw spatial follow the supplied step in 18 of 43 and its own competing step in 24. When spatial led, native followed the supplied move in 6 and its own competing step in 35. Correction followed the supplied option in all 43 on each set. These are exploratory comparisons. Earlier gaze matched across the two driving tapes on only one such case. Only the intervention screen holds the entire preceding state fixed.

[Interventions](run/screens.json) · [Adaptation](run/adaptation.json) · [Full attention and per-pass images](run/pathway_summary.json) · [First divergence](run/first_disagreement.json).

## Did real imagery improve?

When replaying recorded motion, all methods receive the sensed step and identical actions, native-led looks, sampled outcomes and noise. On separate game-engine forks we also replay alternative command sequences with their true consequences. The engine reproduced 31 starts exactly. A one-unit discrepancy in a single pixel channel excluded the remaining start. Only valid frames through the first terminal are scored on these forks, giving 864 steps per seed. Image error is the mean squared error of the decoded map in normalized pixel space. The periphery and the fine crop have separate decoders. Decoding quality can contribute to the results.

| Outcome at or through horizon | Native | Spatial | Correction |
|---|---:|---:|---:|
| Recorded camera endpoint, 15 | 65.6% | 70.3% | 82.0% |
| Recorded camera endpoint, 32 | 38.3% | 39.1% | 74.2% |
| Alternative game camera endpoint, 15, 54 survivors across two seeds | 59.3% | 64.8% | 81.5% |
| Alternative game camera endpoint, 32, 38 survivors across two seeds | 50.0% | 50.0% | 86.8% |

| Pixel error relative to native | Spatial | Correction |
|---|---:|---:|
| Recorded map through 15 | +7.5% [−3.4, +20.6] | −4.8% [−12.6, +5.1] |
| Recorded map through 32 | +18.8% [+8.0, +32.2] | −14.0% [−23.8, −5.8] |
| Recorded fine crop through 32 | +16.1% [+4.9, +28.3] | −15.7% [−25.4, −7.4] |
| Recorded creature cells through 32 | +10.3% [+2.4, +22.2] | −3.1% [−5.5, −1.0] |
| Recorded cells absent from the real prefix through 32 | +15.7% [+7.6, +22.9] | +6.0% [+0.3, +15.9] |
| Alternative game map through 15 | +15.1% [−2.7, +40.9] | −15.8% [−25.4, −4.4] |
| Alternative game map through 32 | +14.1% [−2.7, +38.4] | −20.6% [−35.0, −7.0] |
| Alternative game creature cells through 32 | +4.8% [−2.4, +13.2] | −0.2% [−4.1, +3.1] |

The recorded-trajectory cost on new places also prevents treating correction as a universal fix. These are exploratory safeguards with unadjusted intervals. The primary test was the spatial gain at 15. No policy return, robotics transfer or new memory writer was tested.


## Training overhead

The new signal is affordable. Complete trainer-update measurements are below. The counterfactual timing control is unmodified AP1 without a movement learner. Native in the quality comparisons includes that same detached learner as spatial. The visual correction requires the native model and an additional offline CPU calibration for evaluation. It did not require another world training arm.

| Measured work | Plain AP1 | Spatial plus movement learning |
|---|---:|---:|
| Short update before eye credit | 1.667 s | 1.665 s |
| 152 short updates including 608 sites at 49 alternatives and the 700-step initial fit | 314.8 s | 310.5 s |
| Short update in shadow, after fit | 1.831 s | 1.798 s |
| Active short update before shortcut teachers | 2.121 s | 2.102 s |
| Active 64-step update with shortcut teachers | 2.344 s | 2.343 s |
| Active 256-step update with shortcut teachers | 8.704 s | 8.725 s |
| Full eye release, mean over two worlds | 186.3 s | 187.6 s |
| Full 2,000-window monitor, mean over two worlds | 165.2 s | 168.5 s |
| Per checkpoint, both saves plus bounded encoder diagnostics | 0.82 s | 0.85 s |
| Peak training allocation, warmed comparison | 3.605 GiB | 3.623 GiB |

The updates include data assembly, perception, Mamba, the record, the four ridge stores, full denoiser loss, eye operations scheduled for that update, backward, optimizer and learning the motion head where present. I timed each GPU run alone. The post-bootstrap comparison forked identical model, optimizer, RNG, populated memory and active eye states. The order was plain, movement only, spatial on the first seed and reversed on the second. Each fork ran 28 short and 10 long updates, dropping the first 4 short and 2 long per process from steady-state estimates. On the warmed update mix the full change measured +0.09%, with the two orders giving −0.70% and +0.86%. On the longer matched training logs with the movement learner on both sides, the rotation change measured +0.26%. Measured differences are smaller than timing variation.

I separately ran 248 updates per arm on the first seed with the eye reinitialized and the schedule clock at update 736. This prices all early shapes, including the complete initial eye fit. A private timing fork activates the eye for its last 32 updates to measure the active cost before shortcut teachers. No quality test uses those weights. The early replay is a throughput sample on a warmed world. The actual release time in a run from scratch is unknown.

**25.6 million frames, conditional projection.** Assume a first successful release at 2.56M, ten full releases and monitors, and no restart. This gives 768 initial short updates, 152 during the fit, 1,580 more in shadow, 2,500 active before shortcut teachers, 7,500 active after, and 3,125 long. The estimates are **16.14 h each**, including about 59 minutes of checkpoint work and measured warm-up. I would budget the same for either. Dropping eight instead of four initial short updates brings both to 16.01 h. Pricing all steps at the active post-shortcut rate gives 16.68 and 16.71 h. Startup, thermals and the realized release history can move these totals. The actual 25.6M-frame runs were not launched. These measurements meet the 3% cost target. The motion result is why the proposal fails.

[Full schedule projection](run/price.json) · [Warm forks, matching and learning curves](run/cost.json) · [Early pricing](early.py) · [Clock implementation](timing.py).

## One-step monitor and eye qualification

The standard one-step held-out monitor improved slightly or stayed level, in contrast with the rollout errors. These diagnostics use the existing monitor cohort, including the 16 high-load monitor episodes. The 48 DEV results are also reported separately. The release check is the configured six-draw test. Its candidate sees its own looks at 100%, with independent uniform looks as the comparison. It does not use the place stores on either side. Spatial attention still sees the measured position in its temporal rotations. All outcome guards passed, and the visual lower-bound cutoff is −0.0002. These checks were run in disposable copies after training, without changing the eye that drove the dreams.

| Seed | World | G1 | Visual lower bound | Would publish candidate |
|---|---|---:|---:|---|
| 73034 | [Native](run/73034_native/monitor.json) | 0.0016565 | −0.000323 | No |
| 73034 | [Spatial](run/73034_spatial/monitor.json) | 0.0016380 | −0.003865 | No |
| 94673 | [Native](run/94673_native/monitor.json) | 0.0016812 | −0.001332 | No |
| 94673 | [Spatial](run/94673_spatial/monitor.json) | 0.0016807 | +0.001300 | Yes |

## Decision

The new input can change attention while the visual model continues to follow its own motion inference. More training from scratch might change that, but the present data do not justify buying that bet with AP1. Keep the ridge writer and native denoiser. Use correction as the positive control for a future learned solution. A replacement should first switch the visible consequence at identical history and command, then maintain pixel quality and internal agreement when another model supplies the movement. The next experiment would need to test a learning signal for that conditional dependence.

[Independent recount of 18,432 time steps](run/verified.json) · [Source and rerun instructions](REPRODUCE.md).
