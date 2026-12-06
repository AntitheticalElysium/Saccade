# Overhead budget for the exact eye

The current exact eye did not meet the 10–20% budget. With the
same world checkpoint, 16 streams, two microbatches and seven
actual updates, the first matched chooser averaged 2.250 s
after warm-up. The certified full eye averaged 3.988 s, or
77.3% above it. The 10–20% range on this control is 2.475–2.700 s.
The earlier certified-eye run measured 3.709 s on its own timing
run. Compare the new short timings in the same campaign rather
than combining the most favorable numbers from different days.

## Exact runtime tests

Timings below are the mean of three warm chunk medians, with
each chunk containing 1,024 draws. The counts refer to frozen
streaming draw comparisons under matching inputs and RNG.

| Variant | Warm eye pass | Observed difference |
|---|---:|---|
| Existing CUDA graph | 1.422 s | Exact |
| Keep position on device | 1.567 s | Exact |
| Position on device and grouped copies | 1.525 s | Exact |
| Native-layout fixed-width reset-mask graph | 1.118 s | 56 of 4,096 choices changed |

Both resident-input variants were exact and yielded no measured
wall-time saving. These timings were taken in a fixed execution
order. They disfavor these variants here and do not establish
an intrinsic cost of device residency.

The previous mask experiment also used narrower fine projections.
The new native-layout mask still changes choices. The paired
reset-heavy chunk changes 22 of 1,024, and the physical next-map
and cache outputs differ. Skipping unused physical MLP rows in
the native-shaped commit changes 11 of 1,024 warm choices and
31 under resets. Its graph time on the warm smoke remains about
1.29 s. The exact implementation retains native grouping and
the original MLP shape on those branches.

With the same full-width noise sliced into two halves, smaller
selector batches changed 19 of 1,024 frozen draws. Even setting
that discrepancy aside, overlap did not save time. Serial
microbatches averaged 4.039 s per optimizer update. Overlapped
ones averaged 4.113 s. Both finished seven updates with the same
physical tape and optimizer schedule. The side-stream run had
allocator retries near the laptop GPU's memory limit. These
results leave no measured concurrency win on this device.

## Batched causal verification

Inspired by Jacobi decoding, evaluate a provisional sequence
of real source crops simultaneously with the world in a causal
training-form pass. Repeat with the predicted looks until the
sequence stabilizes. The eye keeps the same predictor and the
same random draws during this test. This tests whether the high
cost is inherent to this runtime rather than to the equation
defining the policy.

Even given the known streaming look sequence, the batched
verifier changes 13–24 choices per 1,024. Its own fixed point
differs in 14–21 choices per 1,024. It needs four to six passes
at about 0.46–0.52 s each after warm-up. On this shape it is
slower than the compiled sequential eye before world gradients
are added. Correctness and timing both fail the replacement test.

Method background: Santilli et al. (2023), <https://aclanthology.org/2023.acl-long.689/>.
The causal fixed-point identity assumes the same evaluation
function. It does not imply bitwise identity between two native
mixed-precision execution layouts.

## Earlier readout

The faster candidate scores from the first existing spatial
block and the belief memory tokens. It keeps the same retinal
crop and recurrent assimilation. World training still uses the
full denoiser and the same conditional prediction losses. The
selector's extra pass can skip the remaining blocks and the
denoiser's standalone K/V commit. The fitted target is the two
centered score channels of the full eye.

The first timing reached 2.646 s per full update, or +17.6%
against the 2.250 s chooser run. It is a different policy.
It shares the full eye's sampled window under common draws
42.0% of the time on the old held-out tape, with mean total
variation 0.175. It nearly matches the natural visual log
score on that fixed-history tape (−0.000011 nats/RGB
[−0.000224, +0.000210]).

The own-history replay is the harder check. Both eyes acquire
one actual sharp crop, update their own beliefs, and the full
world commits its acquired K/V. The test compares those two
policies with recorded motor commands and matched future targets
on 64 natural and 64 independent event episodes. Use the full
conditional fine sampler and balanced screen tiles.

| Earlier eye versus full eye | Paired change |
|---|---:|
| Natural fine-pixel score, nats/RGB | +0.000602 [−0.000070, +0.001277] |
| Event fine-pixel score, nats/RGB | +0.000160 [−0.000854, +0.001212] |
| Natural reward log-score, nats | −0.000734 [−0.002381, +0.000644] |
| Event-anchor reward log-score, nats | −0.010263 [−0.095297, +0.076420] |
| Natural water reacquisition, points | −0.05 [−1.90, +1.56] |
| Natural hostile reacquisition, points | −5.61 [−7.77, −3.55] |
| Event hostile reacquisition, points | −3.90 [−7.05, −0.51] |

Natural hostile reacquisition is 52.87% against 58.48% for
the full eye and 35.77% for the chooser. Water is 31.17%
against 31.22%. The faster read preserves the frozen fine-score
advantage over the chooser and loses part of hostile following
in both panels. The loss is a reason to retain the exact
full eye under a preserve-quality requirement. This evidence
does not select a cheaper default for AP1.

## Timing repeat and eight-step graph

The chooser timing repeat averaged 2.487 s. These short wall
times vary across runs, so show both measured references.

| Full update, mean of steps 2–7 | Seconds | Over 2.250 s chooser | Over 2.487 s chooser repeat |
|---|---:|---:|---:|
| Exact full eye | 3.988 | +77.3% | +60.4% |
| Early readout, one-frame graph | 2.646 | +17.6% | +6.4% |
| Early readout, eight-frame graph | 2.712 | +20.6% | +9.1% |

The one-frame early selector costs 0.275 s per update, compared
with 1.632 s for the full eye and about 0.077–0.080 s for the chooser.
Bundling eight frames into one graph matches the early eye's
probabilities and 3,072 sampled choices bitwise on the frozen
check (three chunks, nine resets). It did not beat the one-frame
implementation in whole-update timing. No below-10% result is
consistent across both chooser readings.

As a diagnostic, select a temperature multiplier by matching
the full eye's probabilities on VAL. The selected logit factor
is 0.875. Applying it to the early eye's frozen own-history
probabilities lowers natural hostile reacquisition from 52.87%
to 51.63%; the full eye gives 58.48%. This reweights a fixed
history, so it does not establish a temperature-tuned eye's
behavior on new trajectories.

## Disposition

The exact runtime remains the native-layout CUDA graph with
eager boundary fallback. On this device, host-copy changes,
width/reset shortcuts, batching provisional sequences, and
microbatch overlap all fall short of the overhead target with
equivalence. The first-block candidate meets the timing target
and retains water following and fine-score behavior on the
tested replays, with a measured loss in following moving
hostiles. No production recipe or original checkpoint changed.

Raw replay profiles are in the preceding runtime directory as
`overhead_replay.json` and `overhead_pruned.json`. This
directory's `run/` contains the update tapes, same-noise
half-batch check, parallel trajectories, early forecast and
reacquisition tables, and the eight-step parity check.
The first half-batch check lacked a config argument; the
successful rerun records the result. The early capture and
timing probes had seed-type and slice-call setup errors which
were corrected before the reported runs.
