# Decide between a matched run and bank changes

Keep the learned model and solver fixed for the carry audit. Run
host, device, and host again at the native 256-step shape, each
with the same warm checkpoint and six updates. Separate data,
chooser, carry, scored forward/backward, bookkeeping, clipping
and optimizer. Log allocation retries, stream synchronizations
and peak CUDA memory. Use one capped process, release each arm's
allocations before the next, and exclude its first update.

For bank sharing, use stored DEV episode write weights and the
real trained bank key projections. Compare centred raw key Gram
matrices and the effective weights on past observations under
the weighted ridge solve. Screen sharing keys alone, weights
alone, and both. Select representative layers using even episode
IDs and report one, two and four geometry groups on odd IDs.
Measure geometry only, without changing trained values or drawing
quality. This screen cannot certify a grouped model.

Review the equal-update and original-reference quality controls
from the 128-update experiment. Comparing at 3,000 updates would
require the original P1.5 initialization and schedule, not another
3,000 updates on top of trained T3. No full fine-tune or grouped
model training is part of this diagnostic.
