# Does ordinary odometry provide a sufficient teacher?

[The latest location design note](../../../saccade/design/PLACE.md) names the missing measurement. Accurate short movements are persuasive in simulation. A badly drifting teacher fails. Would the smaller errors of a reasonably accurate local instrument suffice?

## Before the measurement

Use the calibrated color observations, frozen learned distances and ordinary appearance codes of the [matched test](MATCHED.md). Keep the movement corruption used as *input* to the learner identical. Change only the recorded reference instrument from exact simulated relative steps to the published "good" setting. The recorded displacement has a gain bias changing every 20 m of travel (2% standard deviation), independent per-axis errors of 2% of the step, and yaw noise of one degree per 100 m integrated in quadrature. The script generates this record deterministically from the TRAIN increments. Only this derived observation goes into the path. No position, old simulator point or true depth file enters the fit. The optical distance system is the same frozen fit as in the earlier comparison, using an imperfect movement instrument. This isolates the trajectory teacher with optics held fixed. It is not a fresh whole-agent training run.

Re-use both budgets of 1,000 updates and two random starts, comparing with the reliable teacher. The first pair uses 24 known-development mazes. Also check the other 72 in the same way as [the uncertainty test](PRECISION.md). Keep the two ordinary impairment severities, the shifted-appearance check and the unperturbed control. With identical readouts, compare the fraction of correct predicted addresses relative to integrating the movement alone, and the difference from training on the excellent instrument. The original acceptance test remains positive gains on the impaired and no more than 5 points lost on ideal movement. As a practical comparison of teachers, a cost over 2 percentage points compared with excellent motion under either impaired condition would be meaningful here. These are exploratory controls on reused data.

Also include a reference with the "poor" setting (5%, 5% and 5 degrees), changing **only** the teacher. That perturbation family differs from the independent [older noisy instrument](view_model.py). Estimate position and yaw drift of all teachers on TRAIN for context. No angular, metric or per-episode calibration using held-out truth. No headline run or selection on FINAL.

Use the better [conditioning of uncertainty](PRECISION.md) in each of these tests. The four additional fits are the two reference instruments by two seeds, with both excellent-instrument fits already available. The optical command comparison is calibrated on the teacher actually available. The **extra** movement perturbation is sampled the same way. The underlying readings differ. On the original 24, the first checks match the earlier test. Score the principal contrasts on 72 under the protocol above.

## Outcomes

**A moderately drifting instrument can teach some correction. Its quality still matters.** The good recording drifts 0.183 m in 50 steps, the poor recording 0.501 m. Their mean errors after 1,000 steps are 0.935 and 2.726 m. The teacher reference in each case contains only integrated relative measurements. These are synthetic noise models on the actual training walks. [Sensor ablation](between.py) · [Measured drift](teacher_drift.json)

On the original 24 walks the new estimates gained 4.97 and 1.43 points under impaired movement, while costing 2.04 and 1.96 on good movement. On the other 72 mazes the table reports the paired difference in **percentage points** from integrating motion with no visual update. The optics, geometry of the held-out test and all 7,489 physical opportunities are the same in each row. Intervals resample trajectories, averaging both seeds first.

| Teaching reference | Strong drift | Half the drift | Accurate steps | Error under strong drift |
|---|---:|---:|---:|---:|
| Excellent local readings | +8.60 [6.92, 10.30] | +10.42 [8.66, 12.18] | −3.64 [−4.46, −2.89] | 1.206 m |
| Good odometer | +4.63 [3.43, 5.84] | +5.46 [4.28, 6.72] | −2.45 [−3.38, −1.65] | 1.378 m |
| Poor odometer | +1.80 [1.06, 2.54] | +3.38 [2.43, 4.29] | −1.64 [−2.20, −1.09] | 1.724 m |

The two fits with the good teacher improved by 4.86 and 4.41 points under strong drift. With the poor teacher, those gains were 1.79 and 1.82. Both meet the sign and five-point clean criteria. Neither meets the two-point practical equivalence comparison to the excellent teacher. The shortfall for the good instrument under strong drift is 3.97 [2.86, 5.13] points. Under half drift it is 4.96 [3.77, 6.11]. The weaker teacher's smaller cost on precise inputs comes with less correction on impaired ones. Misplacing the remembered appearance cost about 1.84, 0.86 and 0.20 points in these respective cases. The last contrast is unresolved.

The original question was whether recordings that **lack absolute position or depth** could teach this. These numbers support using a relative baseline when one is available. They do not imply that the learner recovered a hidden global location or that a drifting reference is equivalent to a trusted one. The accuracy belongs to a controlled placement reader with an additional learned displacement expectation. The [full-world experiment](../20261228_camera_world/RESULTS.md) is still the test for a system whose appearance codes, movement forecasting and memory evolve jointly.

[Results and uncertainty](between.json) · [24 good](between-good-722-24.json) · [24 poor](between-poor-722-24.json) · [72 good, fit one](between-good-722-72.json) · [fit two](between-good-922-72.json) · [72 poor, fit one](between-poor-722-72.json) · [fit two](between-poor-922-72.json). Reproduce after [the initial pair](PRECISION.md) with the guarded `motion_fits.py between good:722 poor:722 good:922 poor:922` and the CPU analysis `between.py score`.
