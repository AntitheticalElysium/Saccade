# Matched integrated one-pass T3, 3,000 updates

Use the same P1.5 checkpoint 10, world seed, optimizer moments, stream
state, 64-step chunks, two microbatches, memory initialization and
3,000-update optimizer schedule as the original World-T3 run. Use
eight independent banks and the original FP64 batched solve. Keep
pinned CPU carry. The experimental differences are the ordinary
one-pass writer with existing scalar weight times physical ramp, and
the exact staged alignment used through compiled routes in training.

Compile each block of 64 updates before training on it. Rewind the
data stream to its exact state. Keep causal pose history for active
episodes across blocks, and transfer the context prefix routes at
the boundary. Check episode, time and validity against the compiled
plan before each update can read it. Retain one packed plan instead
of holding all route tuples for the 3,000-update schedule. Verify
shards against the earlier monolithic compiler on the same recorded
history, including routed prefix frames. Verify the dormant memory
at the P1.5 start and live bank gradients with a four-update smoke.

Save complete weights at 500, 1,000, 2,000 and 3,000. After training,
score the existing 2,080-request DEV panel for all four checkpoints
with the high-signal writer, the existing native pose and compiled
aligned reads, and the empty-memory control. Also score the noisy
writer at 1,000 and 3,000. Compare with original T3, HaSH and the
hybrid at shared checkpoint counts, and with aligned original T3
at 3,000. Replay the existing controlled self-fed panel at 3,000.

Keep previous weights and runs read-only. Record failures explicitly.
Run one serial GPU service with a 6 GiB host limit and entry checks.

## Launch record

The preflight service exited successfully. The eight-update route
replay compares 135,023 routes, including 6,533 overlap routes at
shard boundaries, and matches bit-for-bit. All 17 first-update
terms match the empty training control, and all 96 bank parameter
tensors have finite, nonzero gradients by update 4. The training
service `saccade-t3-matched-1130.service` reached update 10 at
16:08 AEDT, taking 3.02 seconds for that update and peaking at
3.80 GiB CUDA allocation. Shard 1 covers 64 updates and compiles
in 11.55 s. Later shards compile on demand, ahead of their first
training update. The same service runs the evaluation queue after
training.

[Cold start check](run/preflight.json) · [Route parity](run/route_parity.json) ·
[Live training log](run/train_log.json)
