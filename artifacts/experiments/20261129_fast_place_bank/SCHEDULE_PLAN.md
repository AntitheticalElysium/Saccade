# Remove per-frame CPU synchronization from the compact bank

The compact bank synchronizes the host separately for episode resets,
write-key changes, feature-width changes, and small innovation checks.
Compute the first three kinds of events once per input chunk using only
its frozen keys, validity, episode IDs and the carried key metadata.
Keep the payloads and numerical solves on the GPU. Accumulate innovation
failures and raise before consuming a completed chunk. Reuse the previous
prefix factorization when committing a group.

Time the same recorded trajectories, learned keys, all-write schedule,
and payloads at sixteen bank streams and 64 and 256 steps. Test grouped
state carry and mid-chunk episode resets. Compare the read, covariance
and payload state against the compact implementation. Check the real
frozen-denoiser panel if the benchmark shows a gain. No change to the
memory content, write policy, time lag, learned model, or training
objective enters the comparison. Predeclare a 1e-5 relative read and
state bar and a 0.1 percentage-point groupwise loss change from the
compact bank. Keep the GPU runs bounded by the recovery memory cap.

The first denoiser replay differed from the stored comparison even in
the untouched native and empty arms. Use both banks in a single replay,
with the same values from one clean-context pass at every write.
Alternate execution order for timing and compare the memory values
before they enter the denoiser as well as the final losses.
