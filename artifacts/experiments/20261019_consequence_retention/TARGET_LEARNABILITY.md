# Target learnability after failed discrete-reference gates

All three fixed-budget reference implementations failed before any TEST was opened.
No constrained/sum/predictive compression arm will be trained against that failed
reference. Do not interpret this as a valid objective comparison.

One final separating diagnostic, registered before fitting: remove the sampled
one-bit terminal bottleneck from the *same* attention-pooled 32-dimensional history
encoder and predict the two native Bernoulli action-outcome probabilities directly
with a Linear(32,2) head. Fit the factual randomized-action binary likelihood for
4,000 Adam(.003) steps, batch256, clip1, seeds11/29/47 and the same episode/index
tapes as before. No auxiliary observation loss, hidden labels or oracle inference.
Also fit a one-hidden-layer classifier of those same native outcomes on the last
frame only, with matched width/budget, as a no-history control. This latter model
has no historical cue evidence by construction. Archive both, including optimizer
and RNG. No model selection or further learner/temperature/capacity search.

This diagnoses whether native delayed targets are learnable by a conventional
network. If positive, it is a learned action-outcome predictive profile, from which
a one-bit preferred-action abstraction can be *derived at evaluation*. It is NOT
successful training of the original one-bit constrained encoder. Do not conflate
these two facts. Native probabilities remain necessary to assess calibration;
the preferred-action bit alone is insufficient for stochastic world modelling.

Evaluate both controls on independent TEST16/TEST32 only after all diagnostic fits
complete. Report factual/fork log loss, calibration against simulator probabilities,
within-root action choice and rare-cue performance; cue erasure, nuisance swaps and
reveal-current-cue controls; output sensitivity to nuisance and ability of that
derived one-bit code to retain independent N bits. Preserve this as a secondary,
post-feasibility diagnosis, not a preregistered original primary success.
