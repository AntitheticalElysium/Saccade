# Time spent checking the world

The first two releases in [the motor-free run](../20261227_ap1_shared/README.md) each spent roughly seven minutes on saving and monitoring on top of two to three minutes on the predictive eye test. The earlier short benchmark which grouped target windows saved about 18% on a limited monitor. Neither clock says how much of a full run can be recovered. Do not change the training program or its schedule while it is running. Measure independently afterward.

## Spatial monitor

A training step streams many worlds in parallel. The original monitor takes them one by one, then each sampled target by itself. Compare the unmodified procedure with grouped targets, and with **independent world histories also processed together**. Every real observation, current-frame spatial read, eight signal levels, previous glimpse, time increment, memory horizon and random draw must be preserved. Keep windows grouped by length, allow only padding to the right of completed worlds, and restore sample order before scoring. The shared address includes the stream, so the grouping has an explicit isolation check.

Check against the actual monitor with an unchanged 2,000 windows per corpus. Require exact identities of picks and inputs including noise, the real token statistics, and the same denominators. Floating-point kernel shape changes can alter individual values. Record per-window agreement, maximum change, signed bias, all sixteen corpus by level differences and overall loss. Use relative drift below 0.1 percent overall and per corpus, below 0.5 percent on any level and per-window correlation above 0.999 as engineering thresholds. Do not silently substitute slightly different readings in old results.

## Eye release

Keep all six draws, the same monitor episodes, common warm-up, two tapes, candidate, incumbent, learned looks, confidence margins and publication rule. Test the empty-memory specialization only inside the evaluator which already supplies a completely blank store. Preserve the response the network learned to a blank, including its projection and biases. Reuse vision and physical features that do not depend on the legal choices. Check every selected look, all five guard readings and decisions, and the original logged result. Require exactly the same windows and publication status. Preserve any disagreement. This does not permit skipping an eye in live play, truncating a bank with evidence, or changing how the eye learns.

## Budget

A short CPU fixture checks the grouping of different lengths, reset boundaries and location identities. No CPU wall time is projected to the training GPU. Use the full trained model when the GPU is free, time synchronized runs with full-precision summaries, and keep a full reference. The remaining motor investigation takes priority. Project only the measured change to the actual full cost, including the checkpoint writes and qualification time. No canonical change.

## An independent recheck of the refusal

At checkpoint six the original gate withdrew the incumbent because it hurt the ordinary visual score. Its challenger was better than the incumbent but inconclusive on that criterion against uniform. Predeclare a separate check using the complete single-life DEV split instead of those same monitor windows. These games are disjoint from eye qualification. Other analyses have used DEV, so this is no substitute for an untouched final test. Keep the entire six-draw protocol including the memory-silent initialization. Reproduce the archived decision first. Evaluate the independent games once for this disputed decision and at the endpoint. No alternative draw count, threshold adjustment, relaunch, promotion or change to the recorded history is allowed by this diagnostic. [Implementation](holdout.py)
