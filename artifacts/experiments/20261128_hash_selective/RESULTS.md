# Exact HaSH updates with selective writes

## Forward timing

The key, value, accepted rows and positive weights are the same for the
dense and deferred updates. The deferred representation is
(P_mathrm{base}-UU^	op). The value readout is updated at each accepted
write, and the dense covariance is materialized after 64 pending slots.
For the tested 2,048-unit sparse scaffold, all 176,400 phase pairs average
8.61 active units and have a maximum of 23. Packing 32 slots therefore
includes every nonzero, with no pruning. The dense state remains allocated.

Timing uses 32 lanes, 48 consecutive frames, 98-channel values, FP32,
63 reads per lane-frame before each write and matched pseudorandom
subsets of the true sparse place features. The padded write-bar width is
fixed per run. Includes consolidation at the end. Hours project the
isolated operation onto 25.6 million frames.

| Accepted slots per lane-frame | Dense symmetric RLS | Deferred sparse RLS |
|---:|---:|---:|
| 0 | 0.11 h | same read |
| 1 | 4.35 h | 0.37 h |
| 2 | 4.99 h | 0.52 h |
| 4 | 5.02 h | 0.68 h |
| 8 | 5.03 h | 1.09 h |
| 16 | 5.15 h | 1.94 h |
| 63 | 6.43 h | — |

This is not a measured write-rate distribution for the learned policy.
A soft nonzero weight still contributes a write. No code changes the
mechanism that decides which rows are accepted.

## Numerical checks

On the 32 longest episodes of the same DEV sample, both update methods
receive identical predeclared 0–2 random accepted writes, independently
of terrain. There were 31,630 actual writes across 31,777 lane-frames.
Across 45,163 archived cell predictions, the two reads agree on 99.83% of
argmaxes. Recall changes from 25,099 to 25,087 correct (−0.027 percentage
points). Relative read RMS difference is 0.048%, with no non-SPD solves.
These results test parity under a supplied mask. They do not predict
recall for the learned write selector.

The FP64 controlled check reproduces dense reads and the positive
write-weight/value gradients with relative errors below 9e-12 across
both implementations. Perturbing later writes in the prefix solve leaves
earlier predictions unchanged within the numerical tolerance. On the two
longest real episodes, the FP32 chunk implementation agrees on 99.96%
of 297,886 read argmaxes, with 0.20% relative read RMS error and no non-SPD
solves. These are numerical equivalence checks, rather than bitwise checks.

## Training cost

Given the accepted writes and weights, factor the observation-space
ridge system once for the chunk. Its leading Cholesky submatrices are the
factors of the prefix systems. Mask contributions from the current and
future observations before assembling the read. This preserves the
full gradient across the original chunk and only materializes the dense
covariance at the existing truncation boundary.

| Native microbatch | Slots / frame | Sequential deferred backward | Batched prefix backward |
|---|---:|---:|---:|
| 8 streams × 64 | 2 | 1.68 h | 0.30 h |
| 2 streams × 256 | 2 | 5.80 h | 0.54 h |

The two original P1 phases each process half the frames. The last column
projects to 0.42 h per pass at two writes per frame. Includes the
differentiable weight head and all 63 reads. The scaffold and accepted
rows are fixed. The preflight checks finite gradients and positive
innovation factors for the timed shapes. Integrated model throughput,
peak allocation beside P1.5, real gate density and within-chunk episode
resets remain unmeasured.

Reproduce with `experiment.py check`, `timing`, `real`, `train-cost`,
`chunk-cost`, and `real-chunk` in the project GPU environment. The JSON
files contain the exact counts and timings.

## Weight head that reads memory

A separate timing feeds the current HaSH recall into the weight head,
so later weights depend on earlier writes within the chunk. The accepted
slots are still supplied. CUDA graph replay matches the eager outputs
and weight gradients and removes part of the launch cost.

| Native microbatch, 2 writes per frame | Eager sequential | Captured sequential |
|---|---:|---:|
| 8 streams × 64 | 2.15 h | 1.69 h |
| 2 streams × 256 | 6.85 h | 4.97 h |

The half-and-half schedule projects to 3.33 h even with capture. This
is the genuinely sequential case. The earlier 0.42 h projection is
conditional on having the chosen writes and weights available. The
first capture attempt used a stale warmup stream. Its results were
discarded and the retry warmed on the capture stream.
