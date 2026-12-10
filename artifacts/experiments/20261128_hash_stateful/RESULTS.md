# Keep the stateful HaSH gate and shrink the training recurrence

The stored state still has 2,048 place units and 98 value channels.
The state is carried at the original chunk boundary. The optimization
preprojects the starting covariance onto the accepted key sequence.
In the smaller observation space, the previous Cholesky factors give
the current prediction of each accepted key before its write weight is
computed. Later cross factors are assembled in 16-frame tiles. The
gate remains sequential inside each tile, and all 63 causal reads for
the prediction loss are assembled in a single batched operation.

For genuinely memory-conditioned hard choices, first run the original
causal memory pass to record the choices. It reads all 63 candidates
and scores them from their observed features and memory reads. Then
replay those choices through the smaller differentiable recurrence.
This is the same conditional derivative as the direct hard gather.
It retains losses through memory reads and recurrent weights across
the entire chunk. A future straight-through or other learning rule
for the discrete choice needs its own equivalence test.

## Warm GPU timing

Projected hours per 25.6 million lane-frames, captured graph, with the
same tested two accepted slots per lane-frame. Queries change each
frame. The full hard-choice rows charge both the causal selection pass
and replay, including a fused two-row factor and the precise sparse
starting projection.

| Path | 8 streams × 64 | 2 streams × 256 | Original half-and-half schedule |
|---|---:|---:|---:|
| Stateful weights, supplied choices, direct deferred update | 1.84 h | 4.92 h | 3.38 h |
| Stateful weights, supplied choices, tiled compact update | 0.90 h | 2.35 h | 1.62 h |
| Actual hard choices and stateful weights, direct deferred update | 1.67 h | 4.98 h | 3.32 h |
| Actual hard choices and stateful weights, causal selection plus compact replay | 1.36 h | 3.71 h | 2.53 h |

Raw timing is in `timing_mixed_changing.json`,
`timing_mixed_changing_tile16.json`, and `hard_probe_fused_sparse.json`.
These are isolated memory timings. The full denoiser, integrated peak
memory, learned gate quality and write-count bursts remain unmeasured.

## Numerical evidence

Both hard paths pick exactly the same indices. Perturbing the starting
readout changes 46–54% of selected slots, so the test is genuinely
state-dependent. Changing future payloads in the replay changes neither
earlier weights nor earlier reads in the reported checks. The small FP64
test agrees across reads, terminal state and gradients within 3e-12.

Mixed precision is important on realistic repeated keys. Initially the
compact and FP32 deferred paths differed on gate gradients by about 1%
at the 64-step shape. The FP64 control shows this was primarily error
in the FP32 deferred reference for the empty-state fixture. A nonempty
start revealed cancellation in the FP32 starting covariance product as
well. Summing the existing sparse covariance columns in FP64 fixes
this. After the same 24 prior frames with two writes per frame, and
under the same subsequent hard mask, both native shapes agree with the FP64
reference within 3.4e-6 relative error across reads, weights, terminal
state and tested gradients. No accepted key support is pruned. This
projection is benchmarked with the fixed sparse scaffold and detached
starting state.

Reproduce with `benchmark.py check --changing`,
`benchmark.py timing --precision mixed --changing`, and the same
timing with `--tile-steps 16 --compact-only`. Run
`hard_probe.py --fused-pair --sparse-projection` for the full timing,
and `precision_probe.py --carried --fused-pair --sparse-projection`
for the carried-state reference. The probes use the GPU and require
`PYTHONPATH` to include the repo root. One compile thread was used
for the small two-row kernel.
