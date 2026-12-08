# End-to-end overhead of the predictive eye

Price the exact Craftax candidate against the saved chooser in the
same normal optimizer loop. For 16 streams and 64-frame updates,
use identical batches, dtype, microbatches, model and optimizer
settings. The 20% threshold is measured against that contemporary
chooser. Report rollout-only savings separately.

Start with launch and state movement. The current replay creates
a CUDA position tensor from a host scalar on every frame.
Test resident positioning and grouped device-to-device
copies independently of the algorithm. Test native-layout
episode masking before using it in any graph. The previous mask
test also used nine-token projections and could not certify this
combination.

If rollout savings alone leave substantial overhead, overlap the
two existing microbatches: start the second half's detached looks
on a side stream while the first half's world update runs. The
eye and world see the same live weights. Preserve both
microbatches, their RNG, the exact optimizer step, reset and prefix
state. Compare against a serial microbatch control so changing
the shape of the inference pass is measured separately from
overlap. No stale eyes, smaller eye, missing observations or
world objective changes.

Run a warm replay, real and reset-heavy chunks, and the normal
short update benchmark. Inspect numerical parity before calling
a faster path equivalent. Stop after these bounded exact
experiments or a concrete hardware limit. No production schedule
or full training run changes.

Two additional separating checks after the exact paths. Verify
a provisional gaze tape in parallel with the same causal
world, and measure whether iteration reaches the native streaming
look sequence. For the alternative readout, fit the original
scorer's two centered outputs from the first physical block and
the existing belief tokens. Keep actual sharp acquisition and
the full world loss. Test held-out policy forecasts and shared
random-draw agreement before interpreting timing. This is a
separate policy prototype, not an asserted equivalent runtime.
