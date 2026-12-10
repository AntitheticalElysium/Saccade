# Keep all eight T3 memory banks and batch their causal reads

The synthetic benchmark uses eight distinct key projections, value
projections, scalar weight heads, and fast-weight states. It reads
a separate target pose for each frame. Committed inputs and synthetic
clean contexts are supplied, so every write can be computed without
reading the bank. Each query sees only the appropriate prefix of writes.
The factorization and its terminal state match the step-wise weighted
ridge system in exact arithmetic.

| P1 microbatch, D=256, value width 256 | FP32 sequential | Mixed prefix | Isolated peak, sequential / mixed |
|---|---:|---:|---:|
| 8 streams × 64 | 2.21 h | 0.20 h | 2.15 / 0.16 GiB |
| 2 streams × 256 | 6.03 h | 0.51 h | 2.09 / 0.17 GiB |

Hours are per 25.6M stream-frames at each shape, measured on warmed
forward and backward passes including terminal state materialization.
With half of P1 at each shape, the isolated memory projection is
4.12 h sequential and 0.35 h mixed prefix.

The all-FP32 prefix has a 1.10% relative read error and 2.89% relative
key-gradient error at 256 steps against the same inputs with an FP64
solve. The sequential FP32 reference is much closer, so that error is
in the all-FP32 prefix path. Computing the innovation and triangular
solves in FP64 while leaving the large projected-state and value
products in FP32 brings relative read error below 1e-5 and all tested
gradient errors below 2e-5 on these two fixtures.

This is a memory computation test. It charges the synthetic key/value
projections, learned weights, causal reads and their backward passes.
It does not charge producing the actual layer-specific clean contexts
or integrating the read into the denoiser. Real carried states,
within-chunk episode resets and end-to-end throughput remain open.
The optimization applies when layer-specific writes and weights are
available independently of the evolving bank within the chunk.

Run `benchmark.py` in the project GPU environment. The recorded
sequential timings are in `fp32_timings.json` and the same-shape
precision comparison in `precision.json`.
