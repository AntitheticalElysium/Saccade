# Fixed CPU audit protocol — projector accessibility and sleep coverage

2026-10-16. Written before the new nearest-neighbour outcomes. No GPU, world/encoder/projector fitting, BN recalibration, active experiment edits or new sealed-set access.

Task 1 unresolved question: the previous small MLP failed even to match a linear reader. Does a fixed nonlinear local reader recover mob information from the same deployed state? Reuse the already opened R59 cache (600 FIT frames / 71 episodes; 565 TEST frames / 40 disjoint episodes). Do not extract new frames or touch the registered evaluation outputs.

One prespecified probe: distance-weighted 5-nearest-neighbour classification in 192 dimensions, using all 37,800 FIT map cells. FIT-only centering/covariance whitening, eigenvalue floor `1e-4 * mean_eigenvalue`. Fixed k=5, inverse squared-distance weights with epsilon `1e-6 * 192`. Evaluate the original saved-BN projected state and backbone-LN positive control, both quantized to FP16 then converted back to FP32 exactly as in the prior control. One shuffled-FIT-label negative control (seed20261096) reuses the projected-state neighbours. No k, metric or regularization selection after observing TEST.

Compare with existing same-panel ridge results; do not rerun completed ridge/BN experiments. Report tie-aware AP/AUC, FIT-derived rate-threshold precision/recall using leave-one-out FIT scores, and paired 500-draw episode bootstrap for backbone-minus-deployed AP. FIT leave-one-out retains neighbouring same-episode cells; it is only threshold estimation, not a claim of episode-held-out validation. TEST remains episode disjoint.

Interpretation: high deployed AP demonstrates nonlinear accessibility and falsifies an irreversible-information-loss interpretation on this panel. A negative cannot prove information loss. Backbone success is a reader positive control; shuffled labels test gross leakage/metric errors. Neither a positive nor a negative establishes future prediction, stochastic coherence or decision competence. Sleeping subgroups are descriptive with denominators.

Task 2: reproduce the historical384 mask from existing reader labels and alive flags; join pool rows to physical episode/time metadata and observed actions/outcomes; distinguish duplicates and temporal censoring from independent evidence. Inspect existing already opened forks for matching state/action alternatives and exact hidden readiness labels. Do not create new simulator rollouts or read sealed evaluation blocks. Report exact labels separately from reader proxies; no reinterpretation of proxy cooldown as exact state.

All new code/results are isolated in this experiment directory and `artifacts/eda/independent_open_questions_v1/`. Prior audit artifacts and Claude's registered outputs are read-only.
