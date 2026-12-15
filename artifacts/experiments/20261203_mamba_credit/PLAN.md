# Does the foveal prediction signal reach and train the recurrent belief?

Use the same source frames, acquisition windows and DEV intervention
rows as 20261203_predictive_eye. Keep the encoder, acuity, predicted
pixels and task readouts fixed. Use the actual GPU Mamba recurrence.
A fine/blur pair shares its history, action, observation context and
one real next-frame target. Apply the project's faithful mean loss
on the nine cells in the source window, scored against t+1. This
isolates a local learning signal without a label or a change to the
sensory budget. Compare likelihood on held-out data as well as MSE.
The earlier full-frame head-only readout used a different objective.

Four arms, one matched seed, 320 updates with eight paired sites per
update, LR 1e-4 for belief parameters and 1.5e-4 for the TSP branch
with warm-up and cosine decay.
- Frozen: train only the existing TSP belief projection and MLP.
- Open: also train the belief embedder, fusion and Mamba.
- Visual: Open plus the P1.5 G1/G2 losses.
- All: Visual plus the regular G3/G4/G5 heads.

The P1 losses use the same observations as the pair with one real
fine history, a native 8-frame prefix and 10 target frames. The
historical gaze forecaster uses the original chooser's teacher,
computed with the frozen tokenizer. All P1 weights are fixed to the
parent harmoniser's 1/sigma. The paired pixel loss uses the parent
G2 weight. Auxiliary branch heads are frozen to isolate their
pressure on the belief. This is a local continuation diagnostic,
with a fresh AdamW optimizer, not a full P1.5 training reproduction.
Paired updates backpropagate through the intervention and action
with the incoming 16-frame context state recomputed from each
arm's current weights. Regular losses use the normal truncated
chunk graph, deterministic noise and a seeded bootstrap subset.

Before training, measure gradient norms, cosines and projection of
G1/G2 and G3/G4/G5 along the paired signal, including the mixers
separately. During training compare the arms directly. Gradient
size alone cannot establish interference. Predeclare the readout:
native full-frame gain on uniform DEV crops, and gain on the same
141 stationary night-creature cases scored in the previous run.
Replay each held-out episode's full observed history from reset.
Report both likelihood gain and matching local MSE, and the
between-arm paired effects. Keep the eye out of the run.

Also fit diagnostic source-creature readers conditional on the same
coarse token, lighting, screen position, and no-fine history.
Add the queried raw fine token, the mixed embedding, the corrected
belief or the post-action belief in turn. Train the single common
reader per representation with both variants and held-out episodes.
This measures readily decodable source evidence. A null does not
prove that the recurrent carry has erased the information.

The spatial fusion stage is also read from its saved coarse, fine
and light inputs, recomputed under CPU BF16 autocast. This separates
the per-cell fusion from the global percept embedding.

The gradient smoke found very large reactive head gradients. To
test how much depends on the short diagnostic history, repeat the
same weighted gradient measurement on eight native four-lane
microbatches, resuming the training streams, record, belief cache
and Mamba carry saved in the original P1.5 checkpoint. Continue
the stream state between the two chunks while leaving weights
fixed. Score the pair at the end of each microbatch where it does
not straddle an episode start. Run this only after the matched
training queue frees the GPU.

Smoke the native losses and the paired gradients first. Run one
GPU job at a time with a memory cap, two host threads and no writes
to the live model or previous experiment directories.
