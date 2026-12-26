# An optional budget test, separate from an exact implementation

Locked before running. Only the motor samples. The current training draw is 5,120 available *patches* with replacement for each frame, shared by all rounds and tokens of that frame. The usual exam draws 8,192 with replacement. Both compare those rows against an abstention logit. Complete recall changes the logit of abstention by log(N / E), with N all past slots in the world and E the current setting. Training and exam consequently have different implicit prior odds of answering. The corrected exam will keep the 5,120 training convention.

Take two further exam windows per large maze at checkpoint 2, the second and sixth of the eight (in time). Keep their histories fixed, including the whole world pass and every look. Discard the first eight positions like the original exam. Plate by plate, run the complete memory, two ordinary training draws, the archived examination budget with both abstention rules, a 1,280 uniform sample and the alternatives below. Score teacher agreement and teacher log loss. Compare action drift and KL from *the same frozen policy reading every candidate*. A second draw calibrates finite-sample noise. Report results by maze on old-memory decisions and on previously paid and never-paid subgroups. A better approximation of the full policy does not guarantee a better policy.

## Alternatives

Divide the chronological ledger into E disjoint strips, starting at the recent end. One independent uniform draw per strip, with log of the strip's size added to the logit and log(N / 5120) added to the null logit (equivalently, subtract this second correction from the first). A strip of size zero is masked. At N ≤ E every source can be read. Linear boundaries give equal coverage. Quadratic boundaries make finer distinctions near the present, where time enters sharply as log age. For N ≥ E, boundary j is j + floor((N − E)(j/E)^p), p = 1 or 2. There is no content screen. Each row has support, with its realized score corrected for inclusion. The estimated numerator and denominator of the softmax each have the full expectation before rounding. The ratio and its gradient can be biased. This is an experimental estimator, never a claim of exactness. Try linear at 1,280 and quadratic at 640, 1,280 and 2,560. No modifications to the denoiser or belief and no extra supervision.

Only consider an alternative for further timing if its KL relative to full recall is no worse in the point estimate than 5,120 ordinary draws, the fraction of old-memory commands that change is no higher by more than one point, and the teacher score has no resolved harm. Check the hardest strata before recommending anything. Inspect a second domain and derivatives if promising. Keep this separate from implementation-only measurements.

## Outcome

I would keep 5,120 offers in the training comparisons. The most promising reduced budget was 2,560 stratified offers biased toward recent times with the stated correction. It narrowly misses the distribution criterion. A more important concern is what it never shows the learner.

The full-memory reference materialized every past slot in pieces of six consecutive decision frames, with the original motor history and no memory limit. For validation the start was also run as a single larger call. The 5,120 control exactly reproduced the CPU motor on the first maze's two windows. The neural networks, data and sensory histories were the same throughout. There were 5,376 observations after warmup, of which 5,347 have teacher commands. On 2,337 of them in 47 mazes, the teacher would change command if it forgot goals or layout older than 64 steps.

| Motor read, old evidence required | Agrees with teacher | Command differs from full | KL from full, nats |
|---|---:|---:|---:|
| Every eligible slot | 46.56% | — | — |
| 5,120 uniform | 46.94% | 3.42% | .00199 |
| 5,120 independent second draw | 46.51% | 3.08% | .00188 |
| 8,192 as examined | 46.30% | 2.91% | .00128 |
| 8,192 with calibrated abstention | 46.34% | 2.65% | .00119 |
| 1,280 uniform | 46.77% | 6.08% | .00674 |
| 1,280 equal strips | 46.56% | 4.58% | .00346 |
| 640 quadratic | 46.77% | 6.97% | .00769 |
| 1,280 quadratic | 46.98% | 5.13% | .00391 |
| 2,560 quadratic | 46.77% | 3.25% | .00216 |

Agreement with the teacher under full recall minus the usual draw was −0.39 points [−1.25, +0.43]. Two independent draws of 5,120 disagree on 4.54% [3.67, 5.42] of these commands. At 8,192, calibrating the null term alone changes 0.60% [0.31, 0.94] of commands. The old exam is slightly more willing to answer. This adjustment is too small to account for the large gap in conditional control. Use explicit calibration and common draws when measuring a budget change. [Trial](budget_read.py) · [Scores](budget_maze.json) · [Analysis](budget_report.py)

## What evidence is at risk?

On the full original eight windows per maze, take the cases where the teacher depends on old evidence, the goal was noticed, and the target has truly been outside the image for at least 65 steps. Count sightings with at least four of the 49 pixels of a patch belonging to the requested object, the same threshold as the previous audit. Check the stored depth against the motor's sky exclusion. Count an observation as having been offered if at least one such source is in the draw. With N source slots and m qualifying slots the uniform expression is 1 − (1 − m/N)ᴱ. For stratification, multiply the miss probabilities of the individual independent strips. These are analytic inclusion probabilities, not model recalls. The criterion detects one visible kind of evidence. Coarser contextual fields and indirect cues can remain available.

| Panel | Decisions | Mazes | 8,192 exam | 5,120 ordinary | 1,280 uniform | 2,560 quadratic |
|---|---:|---:|---:|---:|---:|---:|
| All qualifying | 6,899 | 44 | 96.9% | 94.5% | 78.1% | 84.5% |
| Target instruction never rewarded | 5,946 | 41 | 96.4% | 93.6% | 75.2% | 82.2% |
| Target instruction previously rewarded | 953 | 10 | 100.0% | 100.0% | 96.6% | 99.3% |
| One to ten qualifying observations | 456 | 4 | 61.2% | 45.3% | 14.4% | 21.3% |

The sparse group is concentrated in just four environments. It is a stress case, with no claim of a general frequency. The current learner depends more on destinations that already paid. That explains why an action-only test is a poor guard for new learning on the difficult cases. A smaller ledger sample could make a future cue harder to learn while barely hurting the current policy. [Coverage](coverage.json) · [Method](coverage.py)
