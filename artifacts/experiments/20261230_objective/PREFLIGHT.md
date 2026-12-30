# Before changing the world

The prior AP1.7 had a median early-to-late imbalance in output errors. Its earlier report's factor of roughly 360 compared *mean derivative norms with respect to position in metres* at ages 1 and 256. It did not measure the signal reaching any shared weights.

## Real training graphs

I reconstructed the actual AP1.7 forward and loss paths with the world, perception and all readers intact. Six pairs of distinct TRAIN walks, with the same instrument type within a pair, two pairs per profile. Test blocks 7 and 14 of each pair, carrying the life from reset. Fixed parameters at each historical checkpoint. Percept and action states see their ordinary inputs. Measured partial derivatives before clipping or Adam. Previous history was rebuilt at context noise. Independent draws over 14 references per target match the training distribution. We use the harmoniser scales of each snapshot without updating them.

The [measurement](calibrate30.py) separates derivatives through location, scales and correlation, and heading on the same history. Near includes ages 1 to 4, distant includes ages 64 and above. Denominators are common across the subset and complement, so a ratio reflects prevalence, coherence and magnitude. In the 12 terminal blocks, the median numbers of sampled references per two-stream block were 515 near and 776 distant. Each is scored before and after the percept. These are diagnostic points, not 12 independent training runs.

| Original AP1.7, centre derivative | Update 250 | Update 1,250 | Update 2,500 |
|---|---:|---:|---:|
| Near/distant at the raw output | 58.0 | 213.6 | 208.8 |
| At the percept and action states | 44.9 | 35.9 | 22.8 |
| At mixer 4 input projection | 28.0 | 40.9 | 86.1 |
| At mixer 6 input projection | 23.7 | 28.9 | 46.9 |
| At the first retrieval query projection | 11.5 | 73.0 | 39.3 |

[Raw 250](pressure_250.json) · [Raw 1,250](pressure_1250.json) · [Raw 2,500](pressure_2500.json) · [Summary](gradient.json)

At the final checkpoint the median mixer 4 position norm is 1.13 near versus 0.014 distant. Changing to the squared location derivative at the same weights reverses this balance, with the distant norm **374 times** the near one (median of paired ratios). The matched-scale change raises the distant norm by about 10.8 times. The rest comes from much smaller local pressure. This is a reason to watch short-range damage. Neither absolute gradients at the old optimum nor these ratios predict the outcome of training with the new objective.

The heading derivative behaves differently. Near/distant for the complete angular term is 0.67 at the raw output and 139 at mixer 4. The sensitivity to angle in radians therefore does not diagnose what reaches the raw vector. This test leaves heading intact. [Mathematics and sources](WHY.md)

## Magnitude chosen once

With a completely fresh agent, 12 pairs from the first 24 TRAIN walks, blocks 0, 1, 3, 7, 11, 14. The RMS position gradient on the two belief states, accumulated over 72 blocks, agrees at squared-error multiplier **0.15349287739732986**. A constant multiplier can match total initial position pressure. It cannot match every age or the total gradient of all losses during training.

[All calibration observations](calibration.json) · [Activation and derivative checks on GPU](proof_cuda.json) · [CPU](proof_cpu.json) · [Original four updates](original_prefix.json)

Changing the stated scale changed the old location gradient, and did not change the quadratic one. The new covariance likelihood changes the three private final rows. It gives exactly zero derivative to shared features. The visible predictions and log scores are unchanged at fixed weights. An independent prefix reproduced every recorded non-timing and non-memory-use quantity in the first four original training records. Neither the calibration nor these disposable updates feeds the pilot's initialization.


## Checking the interpretation against the movement-only work

Claude's [companion measurements](../20261231_path_from_movement/RESULTS.md) ask a valuable unit question. Comparing the effect of the same **fraction** of error and the same **distance** answers different questions. For AP1.7 I recomputed the derivative along each observed residual, rather than multiplying two sample averages. With the Student score it is 7q / (3(5 + q)), where q is the squared residual in units of the predicted scale matrix. It is bounded by construction. An actual 1% reduction of each held-out residual at fixed covariance improves the score by 0.00931 at one step and 0.00704 at 256. The mean gradient norms in metres differ by a factor of 362. The actual derivatives of the learned fourth mixer still differ, even though there are more far than near observations in the measurement. Both results are real. Only matched training can establish whether changing this matters. [Units](units30.py) · [Paired intervals](unit_comparison.json)

The separate CPU model received movement and commands alone. At one dose the original likelihood produced 10.32 m error at 256 and its quadratic version gave 9.47 m. Giving that network the *integrated* noisy path as an additional input while retaining likelihood gave 1.62 m, with the path itself at 1.33 m. Its [implementation](../20261231_path_from_movement/path.py) leaves the calibration gradient attached to shared features, matches only the first batch's raw-output gradient, uses one token per time, has different rates and no ordinary world tasks. The input control also changes the embedding and therefore later random draws. It supports the inference that producing a usable path from isolated steps is hard. It does not exclude a problem in the teaching objective, and does not show learned drift correction. None of our student paths here receives the integrated pose.
