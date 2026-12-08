# Predictive eye for the next pilot

## Decision and credit

Use a shared spatial scorer over sensor footprints. Before a look,
read the center and pooled tokens of each footprint from the
world's physical pass. The scorer estimates the improvement in
predicting a future fine observation and the actual consequence
of a subsequent motor action. It uses only information available
before the look. The observed future and recorded action supply
the supervision during training.

Fit differences in post-look prediction scores for the same
future targets, actions, history and noise. A scene-dependent
baseline common to all looks cancels from their ranking.
Choose the future scoring crop independently of the candidate
look. Evaluate equal screen-cell weighting to guard against
target-coverage bias. Keep visual and outcome results separately
measurable. The fitted sum uses TRAIN-only scales in the tested
Craftax recipe. Strong fixed and chooser comparisons, and
calibration on ordinary and consequential events, govern
promotion. Entity, resource and HUD labels are evaluation only.

Keep teaching offline. One shared head scores the 49 permitted
windows with the tested exploration floor. Only one current
fine observation is acquired. The 49-look teaching tape is
offline. Two fixed random teacher looks per scene did not give
a reliable small fit. The sparse training budget remains open.

## Execution

Use the predicted belief, coarse view and valid history to choose
a look. Correct the belief with the actual sharp crop, then
process the action token. Commit the acquired fine keys and
values so future physical queries can read them. The current
physical view never reads its own fine tokens. Episode resets
end the reach of previous cache and recurrent state.

The native-layout eager path reuses the physical residual at
every layer. It skips dummy fine attention before the decision
and duplicate physical attention during commit. Keeping native
tensor shapes in the remaining operations preserves their
bfloat16 arithmetic. Commit stops after the last temporal keys
and values. The existing fixed-segment Mamba path explicitly
zeros a reset row. The reference path remains available for
parity.

Use CUDA graph replay on the verified fixed-width, no-reset path.
Use native-layout eager at episode boundaries and while the cache
fills. Keep graph inputs, crop positions and scoring weights
resident. Capture with autocast weight caching disabled so weight
casts use the current world parameters on each replay. The pilot
runner exercises the normal optimizer loop through this adapter.
The measured rollout and state match bitwise, including after a
live world parameter change. This certification covers the
Craftax route without place-memory hooks. An AP1 port must
preserve its own memory hooks and recheck equivalence.

This is the Craftax pilot design. Promotion or transfer to a
different sensor recipe requires matched evidence. The fine-tune
preserved following and improved nighttime pixel likelihood.
The overall fixed-center comparison and reward advantage remain
unresolved.
