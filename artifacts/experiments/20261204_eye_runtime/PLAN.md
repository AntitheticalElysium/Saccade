# Finish the predictive eye design

Use the previous Craftax own-history replays for behavior analysis.
Simulator labels supply ground-truth terrain, camera motion, body
counters and entity positions for evaluation only. Score reward and
fine vision on frames with no visible entities. Test looking at
changed terrain, newly revealed terrain, visible structures and
changed HUD counters. Align terrain comparisons by world position.
Compare against the previous chooser, fixed center, and the
illumination-matched shifted and shuffled gaze traces. Report base
rates and episode-paired effects. Presence of an interesting tile or
a higher gaze share does not by itself show tracking.

Profile the learned roll-in from the actual 128-update checkpoint
and its saved training carry. Use a device-event breakdown and
warmed wall-clock timings for perception/record/prefix, physical
look, readout/sampling, crop encoder, glimpse commit and Mamba.
Run the native roll-in and these accumulating exact-computation
variants on identical data and random draws:

1. Reuse the physical keys and values after the look. Commit only
   the acquired glimpse through the existing fine cascade.
2. Skip dummy fine queries and unnecessary output heads. Stop the
   commit after the final temporal keys/values. Use the existing
   fixed-segment recurrent inference code for episode resets.
3. Replace grouping by history length with fixed-width masked
   attention. Mask every previous episode key, keep the current
   physical/fine split causal, and verify exact or measured numeric
   equivalence on real resets. Where feasible, graph the fixed
   shape for launch overhead after the eager path passes.

Use multiple warmed chunks and a reset-heavy adversarial chunk.
Verify which variants preserve choices, probabilities, record and
recurrent state, actual committed fine keys/values, and the next
physical forecast. Measure a matched complete training update to
avoid pricing only inference. A faster variant that changes
behavior beyond the checks does not replace the reference. Local
experimental adapters remain separate from canonical AP1 configs.

Finalize the design for a pilot with the empirical risks stated.
Do not start a new long training run or change the eye's objective
as part of optimization.
