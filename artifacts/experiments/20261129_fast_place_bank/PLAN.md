# Accelerate the all-write place bank before changing the architecture

Answer whether the high cost is paid by retaining 62 observations or by
the way the reference computes their update. Keep the learned location
code, 2,048-unit scaffold, all 62 writes, unit weights, 128 value
channels, FP64 inverse state, and every prefix read.

1. Reuse the verified FP64 sparse projection without materializing the
   full gathered covariance. Fuse the symmetric update and compare two
   products for its low-rank subtraction. A compensated split integer
   product follows the high-precision GEMM idea of Ootomo et al.
   (arXiv 2306.11975), with precision measured on Saccade's recurrence.
2. Verify these against the actual dense reference on long moving
   trajectories with real place keys and matched synthetic payloads.
   All innovations must stay positive. Require relative read and carried
   value error below 0.001 before the faster arm enters the real-value test.
3. Replay the selected backend on the original 12,288 stream-frames
   with frozen T3 values, retaining its 2,080-request loss panel. Require
   the maximum groupwise change in paired loss under 0.1 percentage point.
   Measure forward cost at both native microbatch shapes in isolation
   and on real evaluation at 64 steps. This does not price end-to-end
   hybrid training or claim the frozen hybrid's overall loss has improved.

The planned order is a numerical smoke, a long carry check, then a frozen
denoiser replay on the passing backend. Reversible writes and a new read
gate are outside this probe.

Also test exact consolidation of consecutive equal write keys. For a run
of \(n\) observations with the same feature matrix \(H\), its sufficient
statistics are \(n\) and the sum of its value matrices. Solve the small
conditional problem for every causal read, and commit the large state
only when the feature matrix changes. No observation or intervening read
is dropped. Apply the same long-trace and denoiser-parity checks.

Check the existing utilisation mechanism before adding a new one. On
TRAIN requests, fit a copy of the existing channel gates and output
projections to the direct read. Keep the writer, fast weights protocol,
backbone and prior context fixed. Train only the target-frame injections
with the ordinary ramp-weighted denoising loss. On the original DEV panel,
compare fitted vs unfitted and fitted with the direct world read zeroed.
The last comparison distinguishes use of the direct evidence from
merely turning the injection down. This is a read adaptation check rather
than training the hybrid end to end.

The measured key support motivates one further exact reduction. A
feature never used by a write remains independent at its prior, with a
zero value readout. Give features a compact index at their first
nonzero write and update only that active subspace. Preserve every
activated feature and compare the covariance and readout after mapping
back to original feature order. There is no capacity reduction.

After the read adaptation evaluation, time independent stream packing
at 256 steps. Use the same sixteen real trajectories and payloads
in all arms, comparing two, eight and sixteen concurrent bank streams.
Check output parity. A larger bank batch is possible independently of
the denoiser's gradient-accumulation microbatch, but full integration
remains outside the test.
