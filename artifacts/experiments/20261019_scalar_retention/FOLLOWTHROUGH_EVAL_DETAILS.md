# Evaluation execution details fixed before new reader fits or scores

Read with FOLLOWTHROUGH_PROTOCOL.md; primary endpoints/families are unchanged.
This document is fixed while continuation runs, before extracting new evaluation
beliefs or fitting/scoring any new common reader. No endpoint/checkpoint selection.

The true-future Raw native-reader positive control includes the current Raw frame
along with both realized future frames. A change target such as reward/health
increment can depend on the starting value; R54b already established the need for
an anchor. These control inputs are observation-derived only, matching key0
labels. They are never supplied to the learned belief or its common readers.

Native linear ridge also predicts the eight native health/food/drink/energy
increments atH1/H4 as secondary accessibility diagnostics. Its four primary
reward/continuation solutions are unchanged by additional independent RHSs. The
MLP predicts exactly the four registered primary outputs; no competing semantic
targets. Secondary decrement AUROC/AP uses individual branch labels and the
negative predicted counter increment as a ranking score, not a probability.

All-zero reward/all-continuation and a FIT linear action-tape-only ridge are
evaluation baselines. They do not select targets or update the world. Reward
history benefits and within-root action MSE remain the registered primaries.

Every extraction uses the same full or repeated-prefix interface, B16 extraction
and BF16/IEEE/TF32off for all parents and arms. Newly extracted parent features
and both arms are scored together, rather than mixing the earlier numerical
execution paths. Capture actual weights/parent/data/source hashes and timings.
Use the existing opened200DEV episodes and115AUDIT roots as registered. Their
performance is not used to tune the reader or choose a training checkpoint.

Fresh shared linear future-function readout inputs are819 dimensions from beliefs
and action tape, no Raw bypass. Ridge .01 per token query, all output dimensions,
with FIT-only per-function centering and division by sqrt(V). Evaluate squared
proper risk with stored individual-key second moments, not just the two-key mean.

**Scoring precision correction, before reader fits/scores:** the original cache
rounds two-key means and second moments independently toFP16. On the first16
fixed roots,1,919,327/5,287,680 implied two-key variances are negative, minimum
−.00186539. Those moments cannot be used as literal nonnegative proper risks.
For evaluation only, recompute the same fixed RFF functions from the already
encoded, frozen, FP16 Raw futures and retain their means/second moments inFP32.
No bank, bandwidth, TRAIN normalization V, qualification, native label or active
training target is changed. Both arms retain the same original rounded training
targets. Pairwise risk differences cancel a common second moment, but individual
score levels require this correction. Do not clamp a negative proper risk or
silently redefine it as a mean-profile risk. Preserve the original cache.

Native ridge and MLP both standardize inputs with FIT statistics and std floor.1.
MLP128/GELU→4, AdamW1e-3/wd.01,300updates/B128, globalgradientclip1, same fixed
initialization and batches for each model/condition. No native readout gradients
reach an encoder, PI belief or its training future head. Clip only continuation
coordinates for Brier evaluation. Standardize targets using FIT std floor.001.

Two seeds are not a population over training seeds: intervals resample episodes,
keep the two trained seeds paired and report each seed's point result. Family-
wise best-reader selection is forbidden; the registered MLP is primary, linear
ridge is sensitivity. Positive controls show label/readout feasibility and do
not measure achievable conditional forecasts or stochastic trajectory coherence.

Parent scores contextualize the registered relative loss contrast. If both
adapted objectives materially degrade native action/reward accessibility versus
the original parent, a relative REGRET win is not a useful practical improvement.
Report that outcome explicitly instead of promoting it from the relative score.
