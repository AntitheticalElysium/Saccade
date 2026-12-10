# Feasibility failure and revised separating implementation

Before opening TEST or fitting any original comparison arm, all three registered
finite-state outcome-only references fail the <.36 native score gate. TRAIN-CAL
risks are .4685--.4693 and DEV terminal state-1 probabilities are approximately
.999999 with SD <2e-7. Both decoders/encoder trained, but the memory does not
differentiate the cue. This is observed collapse, not a proof that its cause is
uniquely vanishing gradients or that the outcome constraint is infeasible.
Original sources, logs, checkpoints, failed calibration and the original protocol
remain immutable. None of those fits counts as a successful objective comparison.

## Revised implementation (registered before revised fits)

Use an ordinary GRU(12,32) with a Linear(32,2) terminal encoder and exactly the
same two discrete-state decoder tables. Internal recurrent state is now continuous
32-dimensional; the **terminal representation supplied to any decoder/policy**
remains a sampled one-bit code. The proof's one-bit compression result still
applies to that terminal code. This does NOT test whether an entire one-bit
recurrent controller can learn persistence. We will report this distinction.

Train the terminal code with standard hard Gumbel-softmax straight-through
gradients, temperature linearly decreasing from 1 to .2 over the same 4,000
updates. Its forward value is one-hot, so neither decoder sees a soft probability
vector during fitting. The gradient estimator is biased; no exact-gradient or
optimizer-convergence claim is made. At evaluation exactly sum native scores and
policy actions over the two possible sampled terminal codes using softmax logits.
Do not let the decision rule read that probability vector directly.

All four original arms, seeds, datasets, optimizer, budget, readout scaling, learned
TRAIN-only thresholds, endpoints and controls remain fixed. All revised arms have
identical GRU initialization and Gumbel/batch RNG tapes. Reference feasibility gate
is unchanged. These runs have a separate `runs_v2` directory and source pins. No
extension of any original fit or full model training is authorized by this note.
