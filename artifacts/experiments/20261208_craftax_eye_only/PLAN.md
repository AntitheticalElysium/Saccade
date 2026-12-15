# Craftax eye-only test

Use the Craftax P1.5 past-glimpse checkpoint after its 3,000 chooser continuation updates.
Freeze the world, including perception, belief, spatial record, denoiser and outcome heads.
Start a fresh LookHead with the exact configuration, candidate optimizer, teacher, site
sampler and exposure schedule from the final Pac-Man look-token arm. Only copy the eye's
configuration. The fixture begins on fresh Craftax TRAIN streams. Train 5,000 updates,
with 16 label sites every 4,096 emitted frames. The first 600 or more
sites use all 49 looks and 700 head steps. Subsequent label batches compare four looks
and take four optimizer steps with retained bootstrap replay. Gaze shares start at 20%,
40%, 60% and 80% after updates 1,500, 2,500, 3,500 and 4,500. These are scheduled
exposures for the experiment, as in the Pac-Man run.

Validate that the frozen pass and the native trainer present identical inputs to the eye
and produce the same carried tensors, on the initial chunk and after carrying history.
Save the head, its optimizer and replay, serving version, stream and recurrent state.
Exercise resume in the smoke run. Compare a hash of the entire frozen world at each save.

Grade the final candidate on held-out episodes, at 20%, 40%, 60% and 80% against uniform.
Use a common 96-frame warmup, then 24 independently acquired frames per arm. Use two
paired draws per root. Each pair shares factual observations and action/outcome labels,
a uniform choice, the exposure coin and the candidate draw, plus the teacher noise and
next-frame visual probe. Measure next-frame visual log likelihood, realized reward log
likelihood and realized continuation log likelihood. Use one root per episode per stratum.
Sample 100 DEV episodes each for ordinary (zero-reward nonterminal), changed reward
(nonzero nonterminal), and terminal. Use a matched ordinary target from each terminal
episode when available, and a separate 32-episode terminal monitor. Hold FINAL untouched.
Resample episodes, with repeats kept within episode, for paired 95% intervals and the
one-sided 95% lower bound. Also grade the served head at 80% if it differs from the
final candidate. Report cohort counts and the distribution of fixations. The trial tests
the eye on a fixed Craftax world. It cannot measure how joint AP1 training will reshape
the world or whether an actor earns more reward.
