# Faster all-write place memory

Keep the frozen learned place code, 2,048 possible features, one shared
ridge state, every observation, and all eight 16-channel value streams.
No selective-write policy enters these measurements.

## Changes to the update

- **Sparse projection.** Compute the FP64 product of the covariance with
  the supported key entries without materializing a large gather.
- **Symmetric covariance subtraction.** Keep the state and innovation
  solve in FP64. Compute the large outer product with INT8 tensor cores
  using five digits per factor, then accumulate the leading terms in
  FP64 and store both triangles. This is an approximation to the full
  FP64 product, tested here for numerical drift.
- **Identical write keys.** For consecutive repeated keys, use the count
  and every accumulated value. One small ridge solve gives each causal
  prefix read. Update the large state once at the next key change.
- **Untouched features.** A feature no write has touched still has its
  diagonal prior and zero values. Give it a compact index once it first
  appears in a write. This removes work on untouched features. The state
  still accommodates all 2,048 features. The current implementation
  keeps the full allocation and restricts the calculation.

The last two steps are algebraic equivalences for the frozen key and
unit-weight update. The INT8 implementation introduces rounding.
The idea of accumulating a high-precision product from integer
matrix products follows [Ootomo, Ozaki and Yokota](https://arxiv.org/abs/2306.11975).

In 96 DEV episodes, the compact active support is 546 features at the
median and 658 at p90. On changes of pose, the mean squared ratio
of active to full width is 0.072. These are measured support counts
for the current scaffold, rather than a cap or an assumed FLOP gain.

## Timing and numerical checks

The long trace uses eight real DEV trajectories of 1,800 frames,
all 62 writes, and independently generated 128-channel payloads
held equal across arms. Another check uses the 2-stream, 256-frame
shape. All numbers are milliseconds per stream-frame, forward bank only.

| Backend | Long eight-stream trace | Two-stream 256-frame trace |
|---|---:|---:|
| FP64 reference for compact test | 4.597 | 4.785 |
| Fused projection and split products | 1.147 | 1.263 |
| Plus repeated-key consolidation | 0.576 | 1.154 |
| Plus compact active support | **0.387** | **1.105** |

For the 1,800-frame comparison, relative compact read error is
7.11e-5, carried value error 4.04e-5, and covariance error 9.96e-9
in the original feature order. All innovation solves pass. The
lower-precision TF32-only kernel is disqualified by 1.61% read error
and 2.28% carried value error after only 128 frames.

On the real T3 payload panel, the compact bank takes **0.400 vs
4.748 ms per stream-frame**, an **11.9x** speedup. The full loss changes
by −0.00222 percentage points of native T3 and unwritten-pose archived
error by +0.02454 points compared to the reference direct write.
All native arrays reproduce bit for bit. The strict 0.1-point
groupwise requirement fails for the two lighting aggregates only.
The worst change is +0.2196 points, with maximum absolute
per-request lighting-loss differences below 0.00064. The group
metric was set before the experiment and is reported as a miss.

Extrapolating isolated timed shapes to half the P1 volume each
gives about **5.30 forward-bank hours**, down from about 33 on the
reference. The faster real-payload timing projects 2.85 h if
all frames used the 64-step shape. Neither figure includes full
hybrid training, the context-role computation, or value gradients.
The short-microbatch half of the schedule remains expensive.

## Packing the bank separately from denoiser microbatches

Use the same sixteen recorded trajectories and same synthetic values in
all three 256-step conditions, after warming each shape. Stream batches
can be packed independently in the bank, whose streams have independent
state. The denoiser's gradient-accumulation constraint is a separate issue.

| Bank streams at once | ms per stream-frame | Relative read error vs two streams |
|---:|---:|---:|
| 2 | 1.0515 | 0 |
| 8 | 0.3699 | 5.77e-6 |
| 16 | **0.2517** | **5.88e-6** |

This removes most of the small-batch slowdown without changing keys,
writes or payloads. Combining the real-payload 64-step bank timing
(0.4003 ms) and the isolated 16-stream 256-step timing (0.2517 ms), each
at half the frames, projects to **2.32 h of forward bank work**.
Projection is conditional on integrating this bank packing. The
joint-training time is still unmeasured.

## Existing read-in can adapt

Fit only the eight existing gated output projections, copied from T3,
for 160 updates on 1,248 TRAIN requests. The original denoiser, writer,
and causal context are frozen. Only the output injection on the target
frame uses the fitted parameters. The fitted empty arm zeroes the
direct world-cell read while retaining the exact same fitted heads,
native earlier context, and nonspatial slots.

| Change vs native T3 | Frozen direct read | Fitted direct read |
|---|---:|---:|
| Archived, unwritten pose | −27.54% | **−15.57% [−18.84, −12.71]** |
| Archived, written pose | +7.71% | +30.26% |
| All archived | −16.48% | −1.19% [−4.43, +2.56] |
| New cells | +143.90% | +28.49% |
| Full | +29.46% | **+5.27% [+3.65, +7.34]** |

Against zeroing the direct read on the same fitted weights, using that
read improves all archived loss **16.52%** [14.33, 19.34] and
shifted revisits **15.28%** [13.04, 18.04]. Full loss still worsens
**2.81%** [1.18, 4.87] on this intervention. Training the existing
parameters reduces the full regression and retains causal usage on
revisits. The small frozen-backbone fit does not match native T3
overall. An integrated hybrid pilot would test whether a jointly
adapted writer and reader close that gap.

The original head-fit attempt was interrupted around a host OOM and
reboot. The completed backend traces survived. The capped retry
recorded requests in disk-backed arrays preserving the original dtypes,
then fetched one training minibatch at a time. The capture used about
4.1 GiB on disk. Capture, fit, and held-out evaluation finished under a
6 GiB host limit, with a measured peak of about 5.0 GiB.

## Reproduce

The GPU probes use the repository virtual environment with
`LOC_DEVICE=cuda`, `JAX_PLATFORMS=cpu`, and `MAMBA_DETERMINISTIC=1`.

```bash
.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.experiment \
  trace --frames 1800 --modes reference active
.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.experiment replay --modes active
.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.experiment packing
.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.adapt fit
.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.adapt judge
```

## Scheduling the compact bank once per chunk

With recorded chunk geometry available, compute the reset, commit and
start events together on the host, pack their indices, and supply a width
for each update. The payload computations and solves remain on device.
On a write-key change, reuse the previous read's factor and residual
to commit that group. Check accumulated innovation flags once per chunk
before returning any output. A scheduled event depends only on the
geometry, while a read still uses exactly its prefix of values.

Matched benchmark on sixteen recorded trajectories of 512 frames,
all 62 writes, and the same 128-channel payloads in every arm. The
test also inserts independent episode resets and invalid frames.
Timing is the median of three interleaved warmed pairs.

| Chunk | Compact | Scheduled | Forward time reduction |
|---|---:|---:|---:|
| 64 steps | 0.2341 ms | 0.1981 ms | 15.37% |
| 256 steps | 0.2364 ms | 0.1969 ms | 16.73% |

Units are milliseconds per stream-frame. Reads, carried value weights,
covariances, and the compact index mapping were bit-identical for both
chunk sizes. This compares against the compact backend. Its previous
lighting difference from the full FP64 reference remains a distinct
comparison. This optimization prices bank work with geometry available
for the chunk. An online stream supplies new keys as it evolves.

The first attempt to compare denoising with the earlier saved replay
was invalid. The native full-loss rows also changed (0.277% relative
L2), as did the empty and foreign rows. The paired replay feeds one
set of actual T3 write values to both banks and scores both reads
from the same request and noise.

The paired run completes the original 2,080 requests over 34 DEV
episodes and 12,288 stream-frames. All 24 bank chunks are bit-identical
before injection. All reported denoising loss rows are also
bit-identical, including lighting. At eight streams by 64 steps
with real T3 payloads, forward-bank time drops from **0.3767 to
0.2902 ms per stream-frame** (23.0%). The execution order alternates
and the first two calls are excluded from the timings.

With the paired 64-step measurement and the isolated 16-stream
256-step measurement, half the P1 frames at each shape, estimated
forward-bank work drops from **2.18 to 1.73 h**. This includes
geometry scheduling. It remains a projection of bank work with
recorded geometry, before end-to-end hybrid integration and training.
The capped paired job completed successfully.

To reproduce under the same GPU environment, run
`.venv/bin/python -m artifacts.experiments.20261129_fast_place_bank.schedule_benchmark`
for the isolated comparison and append `replay` for the paired
real-value run.
