# Does the frozen belief expose better future-mob probabilities than its sampler?

2026-10-19, registered before any fit or evaluation for this supplement. The first two diagnostics localized HUD
accessibility/feedback; they do not answer whether missing arrivals are absent from the belief or unavailable to its
stochastic output operator. Test this distinction before building another generator. This is a supervised *diagnostic
probe*, not a proposed Craftax-specific world head or a coherent joint generator.

Use D and both plain PI u3000 seeds, native 15-observation real histories. Reuse the fixed TRAIN tape, inverse-sampling
weights and FIT/CAL/AUDIT episode partition, restricting to existing exact-layout-valid rows. Support before fitting:
3,669 FIT draws /2,549 episodes; CAL 481 /331 unused; AUDIT 455 /310. Targets are the three exact future mob occupancy
bits per nonplayer map cell from the existing replay labels. No DEV fitting, threshold tuning, new forks or world training.

Fixed per-cell weighted ridge predicts expected next occupancy, with FIT-only standardization and lambda=1e-3 times
weighted sample mass, intercept unpenalized. Compare current Raw cell + action + cell ID (anchor) against the same inputs
plus local belief256 and action belief256 (belief). Add a position/action-only prior. Higher-dimensional belief is an
accessibility sensitivity, not a capacity-matched causal isolation. Clip predicted expectations to [0,1] before Brier
scoring; no calibration on DEV. A real-successor-token fitted positive control checks label/readout learnability.

Extract every belief stage afresh with frozen FP32/IEEE inference in the same pipeline for TRAIN and DEV, as motivated by
the longer-history execution amendment. Store map+action features; no mixing with historical BF16 beliefs. Require native
last-input/feature repetition identity, future-dummy causality, eval mode, zero BN and unchanged checkpoint/module digests.

Evaluate 3,200 real-history local transitions on the established 200-episode panel. Primary: proper marginal Brier score
and AP per type, overall and at cells/type-frames with no current mob. Primary H1 sensitivity uses the existing 32-key
simulator fan at the matching initial root. Native M8 reader probabilities have both raw and finite-ensemble-corrected
Brier reported; deterministic probes have no ensemble correction. Readers remain frozen: both bank and real-fit readers,
with the independent reader-TEST50/bright sensitivities inherited from the completed assessment. Use 4,000 paired episode
bootstrap draws, report independent episodes and positives. No claim from pooled AUROC alone.

Predicted marginals do not establish coherent joint samples, count calibration or correct stochastic trajectories. If the
belief wins, it localizes accessible probability information upstream of the sampler but does not supply a generator. If
negative, linear readout/GT-supervision/interface limits remain; it cannot prove information destruction. Cross-key scores
condition on full simulator state whereas the model sees a partial history, so do not call fork variance the model's full
Bayes uncertainty. PI_ENTER and the actor pilot remain excluded.
