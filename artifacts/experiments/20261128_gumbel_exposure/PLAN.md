# Can the Gumbel scorer learn from reliable exposure?

Start at the completed Gumbel patch checkpoint at update 1,000. Freeze all
weights outside the memory reader. Reuse the existing C denoiser, read and
Gumbel mask. Replay the flow-matching loss on real percept targets at signal
levels 0, 2, 4 and 6. Keep the entire frame's loss and its usual ramp.

Construct fixed TRAIN and DEV replay pools from separate corpus splits. On
an archived revisit where a group's original pool lacks any usable archived
cell, replace its last candidate with a known corresponding patch. This is
an exposure intervention for the diagnostic. The learned score receives no
witness flag. Condition TRAIN replay on requests with an exposure. Cache
pools and frozen denoiser inputs so the two arms get identical observations,
targets, draws and optimization schedules. Give the prediction-loss arm a
target-aware supervised ranking arm as a positive control. The latter is
only a control for whether the score function and sample can move.

Read deterministic top-five membership on exposed TRAIN and untouched DEV
episodes, along with full and archived prediction loss on the same requests.
Then use the original unassisted proposer and hard top-five read on the DEV
panel. Transfer requires an improvement there. Success only when offered
said patch establishes conditional ranking, not archive retrieval. If
prediction training fails but supervision succeeds, the finding is about
the training signal under this controlled setup. A failure of both arms on
DEV leaves the capacity, features and sample-size explanations open.

## Fixed longer comparison

The first 192 G1 updates showed a small increase in held-out witness
retention and near-flat prediction loss. Extend G1 from the original
checkpoint to 768 steps at the same learning rate. Add G1 at the same
schedule on the exact same TRAIN requests with their original candidate
pool, using a matched seed and asserting equality of request identities and
intervention opportunities. Keep both arms on the same fixed exposed DEV
pools for the rank test and evaluate both unassisted. The 192-step supervised
arm remains the positive control. A second exposed G1 seed measures
sensitivity to minibatch order and Gumbel noise.

The same supervised control also ran at 768 updates to check whether its
limited retention at 192 reflected the schedule. In unassisted evaluation,
count owners needing genuinely archived evidence at the target frame, using
correspondence only for measurement after routing.
