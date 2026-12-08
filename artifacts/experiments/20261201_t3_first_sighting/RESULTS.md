# First-sighting interference in matched T3

## Observation and geometry

All three standard-context replays exactly reproduce the saved
compiled and native predictions on the matched 2,080-request,
34-episode DEV panel, at the level of the reported loss arrays.
The two alternative write laws replay the same historical writer
inputs as their saved anchors. Intervention reads hold weights,
conditioning and scored noise fixed.

The `new` group contains 3,742 cells. Of those, 2,922 are truly
first in-map sightings and 820 are out-of-map screen cells. None
of the in-map first sightings receives a donor from alignment.
The 258 routed entries in the full `new` slice belong to the
out-of-map group. The native whole-view pose query supplies the
read to every first in-map sighting. On requests with only in-map
new cells, active memory increases loss by 15.37% [11.40, 19.82].
The new-cell penalty is positive in 31 of 34 episodes, with the
largest episode contributing 10.8% of the pooled excess.

## Causal read interventions

All numbers are relative to the same checkpoint with its episodic
read empty. Each arm preserves the real historical writes and
substitutes only the indicated read. Empty retains the trained
pose-only prior, using the evaluator's exact tensor and dtype.
The masks use labels only in these experiments.

| Matched T3, high signal writer | New loss | Archive loss | Full loss |
|---|---:|---:|---:|
| Usual memory, compiled target | +14.97% [11.25, 19.28] | −49.38% | −4.61% |
| Empty target, earlier reads active | −0.05% [−0.13, +0.03] | +0.10% | +0.06% |
| Active target, earlier reads empty | +15.16% [11.40, 19.47] | −49.33% | −4.53% |
| Only new target slots active in otherwise empty window | +24.08% [18.48, 30.64] | +0.09% | +2.23% |
| Empty only new target slots | +0.05% [−1.74, +1.87] | −49.37% | −5.94% |
| Empty only first in-map target slots | +0.58% [−1.14, +2.36] | −49.35% | −5.88% |
| Empty only out-of-map target slots | +14.42% [10.57, 18.85] | −49.39% | −4.67% |
| Half episodic strength at new target slots | +2.73% [1.23, 4.31] | −49.38% | −5.75% |
| Keep prior correction on unaligned new slots | −0.00% [−1.80, +1.84] | −49.37% | −5.94% |
| Keep historical payload on unaligned new slots | +14.97% [11.24, 19.27] | −49.37% | −4.61% |

For a native pose feature q, the episodic difference over the
empty prior is `Wd_t q + W0 (lambda P_t - I) q`. The targeted
decomposition uses the exact stored causal covariance and visible
innovations. Removing only the covariance correction leaves the
penalty virtually unchanged. Removing the historical payload
eliminates it. The target-slot injection is sufficient by itself
and dominates the penalty in the ordinary replay. It is a read
from the whole-view RLS fit applied to screen slots whose world
cells have no historical observation.

The same payload intervention reproduces across the other saved
conditions. With training-law noisy writes, active new loss is
+8.72%, with +8.70% keeping payload and −0.77% keeping only prior
correction. Original aligned T3 has +4.03%, with +4.01% retaining
payload and −0.42% retaining only prior correction. The mechanism
was present before integrating the one-pass writer and train-time
alignment. Its larger effect at 3,000 integrated updates is real,
while the effect of learning with memory from scratch remains an
unmeasured training-history question.

[Deployment writer](strong.json) · [Noisy writer](noisy.json) · [Original T3](original.json) · [Geometry coverage](novelty_geometry.json)

## Effective historical coefficients

Reconstruct the native ridge read on the recorded pose history and
realized write weights. Across all eight banks and 155 in-map
first-sighting requests, median coefficient L1 norm is 10.27, with
45.3% negative mass. For 167 written-pose requests it is 1.02, with
1.1% negative mass. The median normalized posterior feature
variance is 0.0716 at first sightings and 0.000167 on written poses.
This characterizes the unsupported read as a signed mixture with
little pose support relative to the written group. The read
intervention establishes harm from the payload. The coefficient
audit alone does not determine how much harm comes from the
negative weights, the selected history, or learned read-in gain.

Original T3 already has a median coefficient L1 norm of 10.07
and 45.1% negative mass at first sightings, versus 1.03 and 1.4%
at written poses. The signed mix is common to both models. Its
measured geometry alone does not explain the larger integrated
first-sighting loss.

[Integrated coefficients](coefficients.json) · [Original T3 coefficients](coefficients_original.json)

## Aligned writing and full-window reads

The recorded comparison used the native pose reader to form the
historical hidden values and past context. The control here applies
the proved FP32 phase routing throughout historical writing and
at every scored context frame, preserving the carried prefix.
With high-signal writes the first-sighting penalty is +15.10%
[11.37, 19.40], compared with +14.97% in the original evaluator.
Emptying only the new target slots leaves +0.03% [−1.75, +1.85]
and retains the archived-cell gain (49.50% error reduction).
Under noisy writes, the same control measures +8.86%
[6.05, 11.75] on new cells, and −0.73% [−2.17, +0.74] with the
unsupported slots erased. Archive error remains 40.70% below empty.
Both contexts applied 219,655 routes and the empty-read arrays
match the old evaluator bit-for-bit. The original context
evaluation arrangement cannot account for the observed penalty.

[Fully aligned, high-signal writer](context_clean.json) · [Fully aligned, noisy writer](context_noisy.json)
