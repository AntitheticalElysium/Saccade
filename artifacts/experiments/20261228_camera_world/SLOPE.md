# Can the original image error supply the correction without two more image samples?

The useful one-transition travel estimate compares the alignment at two nearby gains. There is an even simpler possibility. With perspective projection Π and one rigid rotation R,

    Π(R d r + exp(s) t) = Π(R exp(−s) d r + t)

for a ray r, positive distance d and translation t. Thus the derivative of the image error with respect to a log change in travel equals **minus the sum of the log-depth derivatives** for a common change to the depths. This holds away from visibility boundaries and where the projection denominator is not clamped. Edge-aware depth smoothing is invariant to a global log shift. The derivative with respect to *travel* vanishes for pure rotation. This identity says nothing about the usefulness of a derivative from a noisy view. The learning algorithm could still need a more robust estimate.

First verify the derivatives directly, then compare a single observed warp's local slope with the two-sided comparison from [the linked cue](LINK.md). Use the same training recordings, the same one-step interval, the same scalar confidence, the same three fitted coefficients and the same 24 and 72 development panels. Refit the coefficients on the new statistic because its units differ. Require a positive gain in drift with at most five points lost on clean movement. Preserve the other results and report the change in performance. This measures an immediately available signal. A gradient produced by a standard update is *late*. A local spatial derivative for the current observation would need to be provided with that observation. Do not count it as free until a full implementation is measured.

[128 double-precision checks](derivative_identity.json) matched the two derivatives within 1.2×10⁻¹⁶. Pure rotation gave zero gain derivative. The local slope correlated 0.966 with the two-sided response on TRAIN. In the [fixed-confidence control](slope.json), the slope improved impaired addresses by 4.24 [2.10, 6.41] and 3.38 [2.37, 4.41] points on 24 and 72 walks respectively. The clean-motion costs were 0.29 and 0.45 points. The two-sided estimates gave +4.73 and +3.75. The two tests used the same one-step statistic and form, with respectively fitted coefficients.

**Precommit for the frozen learner.** Repeat the live map and motion test with the score derived analytically from the current observation. Compare the same four uses of sight on the original and remaining walks. Keep the coefficients frozen. Require a clear gain over the landmark-only result on impaired movement, at most 5 points of harm versus precise integration, and no more than 1% harm to the actual picture loss. The 24-walk development panel has been seen throughout this work. This is a test of the physical signal on previously fitted networks, not a new full training test. [Reference](slope.py).

## Full world response

The [one-view response](one_view.py) reproduces the individual derivative test exactly for the first two 64-step sequences. The [integrated causality test](slope_check.json) passed. On the 24 walks with earlier choices made on this panel, the derivative gave 24.03% with drift versus 20.73% using only the landmark update. On the other 72 it gave 25.01% versus 20.34%. The 72-walk contribution over landmarks was +4.67 [3.58, 5.76] points. It cut G1 by 0.35% relative to the map alone.

Compared to simply integrating the reported movement on these 72, this learner improved by **8.24 points [6.97, 9.59]**, lost 2.44 [1.74, 3.28] on accurate motion, improved returning-cell error by 2.02% [1.42, 2.61] and reduced mean position error from 1.962 to 1.193 m. Compared to two-sided sampling, the derivative lost 0.90 point on the original panel and 0.17 [−0.22, 0.57] on the second. I prefer the single derivative as the candidate for further work. Even the strongest address result still misses about three of every four of these samples. This is a projection score for one old sample, not a navigation score or a measure of whether the entire memory has forgotten.

[Original 24](live_slope.json) · [Other 72](live_slope72.json) · [Contrast with finite differences](pilotslope72_paired.json). One evaluation process received a termination signal after completing two of five conditions. I confirmed a free device, kept the atomic outputs and repeated only unfinished work. The research harness recomputes the local gradient at test. The [AP1 price](PRICE.md) does not claim to include this extra intervention.

## Evaluation on the other 72

| Measure | Integrate only | With both corrections using this derivative |
|---|---:|---:|
| Correct old sample in drift | 16.77% | 25.01% |
| Mean position error in drift | 1.962 m | 1.193 m |
| Correct old sample with accurate movement | 69.65% | 67.21% |
