# Separate current-state correction from transition correction

2026-10-19, after seed 1's endpoint results, before scoring increments. Latest-real nearly reaches the all-real endpoint
errors, but PI directly copies many HUD tokens. Supplying a correct present counter can improve the next counter without
improving the predicted change. Add a CPU-only algebraic decomposition and a copy-current baseline to prevent interpreting
this as evidence that self-fed training will repair dynamics.

For each arm, subtract the frozen reader of that arm's actual last input frame from its predicted successor counter. For
native, the last input is the preceding native forecast (real root at depth 1); for latest-real and all-real it is the
matched actual frame. Compare these read changes with the exact factual increment and with zero change. Report MAE/MSE,
paired episode intervals, rare-event discrimination and expected signed changes on true events. A semantic reanchoring of
native increments to the exact real current counter is an analysis control only, never fed into the model.

This distinguishes inherited counter offsets from predicted changes in the readout. It does not make the native prefix a
correct alternative factual history, eliminate stochastic branch divergence, or show that a mixed history is on-manifold.
Both endpoint and increment results remain necessary. Neither alone establishes that a training intervention will work.
