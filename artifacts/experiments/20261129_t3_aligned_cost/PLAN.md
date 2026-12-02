# Price T3's aligned read and separate its training costs

Keep the trained T3 checkpoint, all eight view banks, and the learned
place-code correspondence with local competition. Compare the existing
route and a cheaper implementation using cached view-pair scores, only
computing selected aligned reads. Keep the same causal archive and
local availability, with no candidate shortlist or coverage rule.
Compare both arms in one frozen replay, including source decisions,
exact and unwritten archived cells, new cells and full loss. Time the
reader at sampled evaluation requests and at all new frames.

Separately time current native T3 training and P1.5 with memory off at
the two native update shapes, with the same frozen start and objective.
Measure the extra context-role forward and its bank-internal forward
portion. The read optimisation does not remove either T3 training
cost. Do not compare a reader-forward timing with total training time.

Use the recovery host-memory cap and independent processes for the
bounded timing runs. Keep all trained checkpoints untouched.

Test a training carry improvement with the same clean context. Store
pending hidden states at the BF16 precision of their only consumer,
the autocast linear value projection. Verify the projected result
is bit-identical, and copy new carry directly into the existing
pinned host buffer. In the clean-context pass, stop the last block
after its value capture and omit the output heads, since all later
output from that pass is discarded. Time both native shapes at the
same starts and check the full objective against the native arm.

The first batched view-pair run changes numerical ties between the
archive and local scorer. Test caching whole ordered candidate pools
to preserve the original scorer's matrix shapes and decisions.
Measure the memoized route with both the original sparse bank read
and the grouped donor read.

Measure whether staging the cache misses removes the remaining
latency. Compute phase embeddings and transfer the results together,
while issuing the same ordered FP32 matrix score for each pool.
Time both bank-read implementations on every new frame. Compare
donors, selected slots and losses against the original path.

The initial current-environment T3 timing ran out of GPU memory during
backward. Release the old context state and evaluator-only arguments
after bank reads and carry have been produced. Both timing variants
use this lifetime reduction. Autograd still retains its own tensors.
