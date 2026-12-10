# Stateful write weights with a smaller exact recurrence

Use the same recurrent write-weight head as the prior HaSH graph probe.
Each weight receives the current prediction of its accepted key, with
gradients through that prediction and every earlier write in the chunk.
The hard accepted slots are supplied to both arms. Use the same sparse
2,048-dimensional scaffold and same 98-channel payload, with 63 reads
before each update. Measure both P1 microbatch shapes.

Project the starting covariance onto the admitted keys once. Extend its
innovation Cholesky factors in time order, computing each weight only
after reconstructing its current read. Reconstruct the full prefix
reads in one batched operation and materialize the same terminal state.
Compare reads, carried state and gradients to the full deferred update.
Also perturb future payloads and verify earlier predictions and weights
stay unchanged. Use only bounded GPU checks.

The method is conditional on an admitted key schedule. It preserves the
dependence of learned weights on memory. Truly adaptive hard acceptance
would still need an on-policy read before its choices are available.

The compact full-chunk sequence still spends nearly 2.33 h per projected
pass. Split its observation-space Cholesky into 16-frame tiles. Form
later cross factors once per tile and keep every per-frame gate
evaluation within the tile. This factors the same system and is not a
training detach or a change to when the write is visible.

## Charge memory-conditioned hard admission

Use a test head that scores each current cell from the current HaSH
read and observed value. Run a causal no-gradient pass to record its
two hard choices per frame, then differentiate the compact replay
through the chosen weights and their prior reads. Compare with the
direct differentiable hard gather. Charge both memory passes and
verify that changing the starting memory can change choices.
The hard gather has the ordinary derivative with choices fixed.
This test does not supply a learning rule for the discrete choices.
