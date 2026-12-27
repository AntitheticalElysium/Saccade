# Can a camera learn movement reliability from the first run?

The [lagged learner](DELAY.md) produced evidence about the instrument, but gave it the wrong consequence. The [scalar calibration](CALIBRATION.md) met the criteria on the 24 original walks but used a frozen learner and 96 more examples of whole walks. We want to find out whether *those extra walks or that timing are necessary*. This follow-up must be separate from the throughput screen.

1. Start with the [first learner](PILOT.md) again. Same seed, same 512 TRAIN mazes, same relative movement teacher and corruption, same three Mamba rounds, world training and self-supervised color lesson. No extra trajectory, true depth, target position, demonstration or pre-fitted model. Keep the same 1,024 updates. At the start the controller gives no supplemental scaling.
2. Every stream already knows what movement it predicted last and what it felt. Use **only the errors already computed by the movement head** on the preceding complete training interval. Form the same nine numbers as in [the prior experiment](DELAY.md). Each forecasts the reliability of that local instrument. Do not reuse a summary after a reset or within the same interval that created it.
3. Let the entire world's ordinary update finish. The per-step reference error for deliberate degradation was available in the just-completed data. Compare it with the still unscaled variance that camera would have used. Fit the **same single scalar** for future observations without backpropagating the extra measurement into the rest of Saccade. Positions can still teach the rest of the camera. This separates calibration of physical inputs from the question of whether a corrected trajectory is useful. As a practical test, calibrate from the last 1,024 available summaries every 64 optimizer updates. This fit retains compact statistics rather than observations or complete activation histories. The cadence and window are engineering choices for the experiment. They are not a requirement for a long run.
4. Score the final weights and calibration, comparing to the same learner with the typical constant and without correction. Include false matches, precise readings and the [unchanged thresholds](PILOT.md). If a calibration learned from the last packet fails to distinguish gains around rest and after sudden changes, report this separately. Require positive value of the cue itself against a constant on at least one sensor. Test the other 72 if it meets the 24-walk criteria. A blanket downscaling of every movement uncertainty would give a misleadingly easy victory on clean readings.

This is a bounded diagnostic. It must earn the additional clock and active-eye work before being proposed for AP1.6.

## Outcome

The calibration routine validated against the [frozen fit](CALIBRATION.md), and a 256-step [intervention and training check](online_check.json) passed. I carried it through all 1,024 updates. All 16 calibrations converged, using 8,184 summaries in total. The [compact history](online_fits.json) records each refresh.

**The direct transfer to from-scratch learning failed the early gate.** Counting with this learner gave 16.95% on drift, versus 18.86% using the corrections. The difference, +1.91 points [−0.45, 4.24], was unresolved. The penalty when motion was correct was 6.64 points [3.98, 9.49]. On the precise path it beat its own best constant by 18.94 points, but on the impaired path it gave up 2.93 [1.25, 4.75]. These are estimates from one fit on the 24 development walks. [Procedure](online.py) · [World history](online.json) · [Replays](online_scores.json) · [Constant comparison](within.json). This result does not meet the criterion for the additional 72-maze test. It also does not justify abandoning localization. The location module, the producer of the confidence features and the consumer were changing at the same time.

## What still differs between these tests

The model in the two-state study learned with a continuously changing scale. The static test froze the producer of prediction errors, used additional trajectories for calibration and deliberately left the scale out of the developmental updates. The number of training summaries also differed. The fact that the **two worlds** give different results cannot by itself decide whether or when to activate scale.

Here is a paired separating test. Use just the original 512 training walks. Fit the same scalar *after* the initial learning for both of the final worlds. Recompute the statistic at the same age, with the same uncorrected scale while collecting evidence. Take the same 96 walks and simulate the same eight levels on each. Estimate from the same number of summaries in both. At test give each world its recalibrated read. Measure the precisely sensed and impaired scores and compare to the same world's original scale. This tests how much the changing results reflect calibration conditional on a fixed world. It leaves joint weight development as a possible cause. Also check a publication time appropriate to the longer half. Do not change the price forecast to assume an untested calibration cadence is free.

## Separating the data source from the changed training

I instead measured each producer at a stationary point. Keep the weights it already has. Replay 96 TRAIN walks that the learner has already trained on, fit on precisely the same movements and evaluate each frozen model. This eliminates a concern about needing extra training maps to teach the simpler calibration. The results are paired within each world model.

| Learner and calibration | Drift, change versus counting | Precise, change versus counting |
|---|---:|---:|
| Original joint learner, extra 96 TRAIN walks for fitting | +3.87 [2.23, 5.59] | −2.16 [−4.04, −0.69] |
| Original learner, 96 reused TRAIN walks | +3.79 [2.14, 5.50] | −2.24 [−4.11, −0.73] |
| Learning alongside an active calibration, served as learned | +1.91 [−0.45, 4.24] | −6.64 [−9.49, −3.98] |
| Same active-calibration learner, stationary fit on 96 reused walks | +2.61 [0.07, 5.09] | −6.97 [−9.84, −4.25] |

A late fit on the original learner worked almost identically on extra or reused games. On the other learner, replacing its final calibration did not cure the problem. This locates a difference in what developed with the scale **active**. It does not distinguish immaturity of the movement head, adaptation to the initial low scales, changing ranges, loss balance or an effect of the particular short schedule. On the original learner the extra exposure cost 57.33 s, including model setup after program entry. [Fit on earlier games](retune-pilot.json) · [The same games on the second learner](retune-online.json) · [Shared evaluator](retune.py) · [Paired estimates](within.json) · [Time](fit_cost.json).

I would let the sensor, the physical camera update and the three reads learn from the first step. Fit the **one scalar confidence adjustment** at a stationary checkpoint and compare its effect at that same checkpoint before serving. This is an engineering recommendation based on repeated observation *within* one run. Its effect on training after that point has to be measured. There is no support here for permanently freezing the camera or introducing a second world model.
