# Frozen secondary scoring clarification, before TEST is opened

Original fits, source pins, budget and primary endpoints remain unchanged.

1. Aggregate loss is over different scored coordinates across some conditions;
   it must not be compared as a common objective without qualification. For the
   three identical-static-input arms, additionally compute the same view-A64-target
   BCE from their saved final checkpoints. signal_target64's nuisance outputs are
   untrained; score them only to expose the tradeoff, not as a calibrated baseline.
2. For2048 fixed TEST episode indices, swap view-A static appearance for independent
   view-B appearance, retaining the EXACT same observed signal history. Report the
   RMSE of native signal probabilities and their across-episode standard deviation,
   alongside their proper signal forecast scores. A constant useless predictor is
   perfectly invariant; low view sensitivity alone is not a success criterion.
   No claim of invariant internal vectors or architectural localization follows.

These are frozen read-only summaries of the same final models, not additional
training, model selection or a SODA/projector reproduction. Invariance claims must
use the supplied valid renderer correspondences rather than presumed semantic
equivalence.
