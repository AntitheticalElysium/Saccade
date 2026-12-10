# Objective A reassessment: bounded real-data estimation/cost audit

2026-10-19. User asks whether full matrix regret is justified over scalar and
intermediate formulations. This is not a new objective-training campaign.

Use only the existing native TRAIN cache:285 four-observation windows/279 episodes.
Predict observation3 from observations0:3 and actions0:3 (current action2), without
using future observations as predictor inputs. Fixed192-dimensional RFF targets
per each of81 positions reuse the earlier TRAIN-calibrated scales and seed.

Fit only small frozen-feature kernel-ridge reference predictors, three episode
folds, fixed ridge .01, no DEV/model selection. History-blind baseline sees current
action plus intercept; reference sees the full uncompressed three-frame Raw
history and past/current actions through a fixed linear/bilinear kernel. Copy of
the last observed test vector is a candidate for diagnostic risk comparisons,
not the history-blind baseline. This restricted reference is not assumed adequate.

Measure actual reference-fitting and prediction times; cost of diagonal errors,
full81x192x192 error matrices and spectral decompositions; ordinary/shared future
head forward/backward cost on these cached real inputs. A head timing is not a
Mamba/world-training timing. Measure tensor sizes explicitly. CPU2threads only;
driver access currently fails, so do not extrapolate a claimed GPU timing.

Inspect indefinite skill matrices, positive direction counts, effective spectrum,
and copied-state versus reference performance. Split TRAIN by episode in two
halves. Select scalar/trace/full worst directions on one half and measure their
denominators and risk gaps on the other. Matrix floors 1e-4/.01/.1 of the top
positive eigenvalue are sensitivities, not statistical qualification thresholds
or hyperparameters selected for future training.

Use32 episode bootstraps on8 uniformly spaced positions to measure spectral
uncertainty in the estimated skill matrix. Reuse fitted cross-fold predictions;
these bootstraps omit reference-refitting uncertainty and are explicitly a lower
scope diagnostic. No semantic labels train or weight anything. No synthetic data,
world/encoder training, simulator collection, GPU use or old artifact edits.

The cache has three-frame rather than15-frame inputs, one factual action/target
per window, and285 rather than a large training population. Results diagnose this
calibration estimator and measure this hardware; they cannot determine the best
objective or prove absent information/action-conditioned sufficiency.
