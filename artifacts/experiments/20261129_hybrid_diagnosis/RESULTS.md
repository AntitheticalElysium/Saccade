# Why the hybrid trails T3 at update 2,000

## Matched checkpoints

2,080 identical requests from 34 DEV episodes. The hybrid checkpoint
was saved before the training service was stopped. It had the same
P1.5 parent and ran the same original 3,000-update learning-rate
schedule to this checkpoint.

| Loss group | Hybrid vs intact T3 | Hybrid vs its own empty bank | T3 vs its own empty bank |
|---|---:|---:|---:|
| Full | +1.26% [0.74, 1.80] | −0.68% | −2.00% |
| All archived | +9.85% [5.69, 14.75] | −6.13% | −14.79% |
| Archived, exact written pose | +44.37% [34.68, 58.25] | −6.45% | −35.28% |
| Archived, unwritten pose | −6.63% [−9.93, −3.75] | −5.90% | +0.38% |
| New-cell group | −2.03% [−4.53, +0.84] | +4.01% | +5.67% |

The exact-pose group adds 1.061 percentage points to the hybrid's full
gap relative to T3. Recent returns add 0.320 points and unwritten-pose
archive gains remove 0.332 points. The hybrid full loss is 0.71% above
P1.5 on the same panel [0.21, 1.22]. The frozen hybrid's correct memory
also beats foreign memory by 7.54% on archived cells and 2.84% overall.

The two original empty read controls differ by −0.093% on full loss
[−0.27, +0.07]. T3's empty read retains its learned pose-only prior.
A zero-injection control below removes that prior as well.

## What the hybrid can use

The given-value oracle improves exact-pose archived loss only 0.92%
and shifted archived loss 1.61% on the hybrid. Providing the projected
values of the most recent frame at the exact same pose improves loss
0.82% [0.12, 1.44] on all 1,207 exact-pose archived cells. Its difference
from the independently chosen latest-per-cell oracle is +0.10%
[−0.17, +0.43]. This restricts the intervention to the archived slots.
It tests already learned values and read-in, holding training fixed.

On the same realized checkpoint, half the read loses 3.32% of exact
revisit quality and improves new cells by 2.72%. Twice the read
improves exact revisits another 6.03%, while worsening new cells by
8.99% and raising full loss 0.47%. A uniform gain change recovers
little of the exact-pose gap and has a clear cost on first sightings.

The value forward recurrence matches the prior scheduled all-write
bank on four predetermined real chunks. Covariance matches bit for
bit, the maximum relative read error is 4.72e-6, and the maximum
relative carried-weight error is 4.87e-6. The dense value-adjoint
preflight gave relative error 6.64e-7. These checks exercise the
numerics under the hybrid's intended carry policy.

## Isolating changes in T3

Both replay baselines reproduce all the native memory loss rows bit
for bit. The replay varies the read produced on T3's unchanged frozen
projected values. Effects are against intact T3.

| T3 read intervention | Full loss | Exact archived loss |
|---|---:|---:|
| Keep only the hybrid's calibrated world slots | +0.026% [−0.020, +0.075] | +0.028% [−0.066, +0.108] |
| Unit weights for all writes | +0.138% [+0.074, +0.193] | +3.331% [+1.853, +4.571] |
| Both changes | +0.149% [+0.078, +0.224] | +3.270% [+1.778, +4.509] |

With both changes, T3 retains a 33.17% advantage on exact archived
cells over zero injection. The trained hybrid still trails this
controlled T3 by 39.80% [30.17, 54.11] on exact archive and 1.11%
[0.63, 1.64] on full loss. It still leads at unwritten poses, by
6.39% [3.96, 9.27].

T3's learned pose-only prior changes empty-bank full loss by just
−0.008% versus zero injection. Hybrid empty against T3 zero is
−0.101% [−0.277, +0.058] overall and −0.145% [−1.07, +0.82] at
archived exact poses. This supports attributing the measured gap
to the memory contribution of the realized models.

Over valid world slots, the hybrid injects 26–45% of T3's residual
RMS in the first seven layers and 82% in the final layer. Amplifying
this read moves the recall and novelty losses in opposite directions,
so a uniform gain change does not recover T3's use of memory.

The architectural swap traded some of T3's learned repeat-view
advantage for transfer across poses. The real recurrence parity
check and frozen single-factor interventions make errors in the
tested numerics, the direct effect of unit weighting, and dropping
non-world slots unlikely explanations for most of the gap. The
direct bank and read-in learn together with new value projections.
The frozen interventions cannot assign the remaining difference to
one particular training-time choice within that joint change.
