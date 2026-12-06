# What the predictive eye follows

All behavior statistics below use saved held-out own-history
replays. The main tape is 64 Craftax episodes and 8,192 decisions.
Tests of non-entity selection condition on no visible mob or arrow.
The player and HUD remain visible. Labels are evaluation only.

## Water and place following

Track the same physical tile through an actual camera move. Require
the old chooser's sampled crop to contain it, the tile to remain
visible and the old crop to miss it after the move. Measure the
candidate's probability of covering it at its new screen position.

| Entity-free world-cell reacquisition | Previous chooser | Learned eye | Time-shifted learned eye | Fixed center |
|---|---:|---:|---:|---:|
| All terrain, 2,617 opportunities | 10.0% | 13.6% | 13.3% | 21.4% |
| Water, 60 opportunities in 22 episodes | 10.1% | **31.2%** | 9.2% | 15.8% |
| Trees, 129 opportunities | 11.8% | 4.8% | 10.2% | 22.0% |

Water's paired gain against the chooser is +21.17 percentage
points [8.50, 33.55], and +22.05 [8.76, 34.73] against the
time-shifted control. The second frozen scorer has 29.1%
reacquisition. The fine-tuned checkpoint retains 29.8%.
After matching the old and new screen cell and illumination of
water opportunities to plain ground, the gain over time-shifted
gaze is 20.57 points [6.02, 36.35] larger for water, from 57 matched
water opportunities in 21 episodes. This is exploratory evidence
for a static feature. The fixed comparison remains imprecise.

On 34 entity-free steps preceding a recorded drink from a
front-facing water cell, the learned eye's coverage is 16.86
points [8.50, 23.97] above the chooser and 13.76 [2.26, 22.73]
above its time-shifted control. The fixed center covers that
front cell more often. At low drink levels excess water coverage
over the chooser and shifted control remains unresolved. These
tests leave thirst-directed sensing open.

## Where the older chooser leads

- General terrain reacquisition matches the shifted and shuffled
  controls. Ore and built structures are unresolved. Tree
  reacquisition is lower.
- After a camera move exposes new tiles in a mob-free view, the
  learned eye covers a new edge on 24.1% of eligible frames
  versus 55.3% for the old chooser. Coverage of actual world-aligned
  terrain edits is 16.4% versus 25.5%. The learned eye also covers
  the front tile less often on generic interaction steps.
- The learned eye allocates 41.3% of its looks to windows touching
  the HUD in mob-free views, versus 34.5% for the chooser.
  The old chooser covers changed health, food, drink and energy
  digits more. General HUD coverage and tracking a changed digit
  measure different behavior.

On 738 visual probes over 56 episodes without a visible mob or
arrow at either source or target, the frozen learned scorer
improves the native conditional fine score over the old chooser
by +0.00273 [0.00166, 0.00384] nats per RGB value. The fixed-center
comparison is unresolved. After the matched fine-tune, the
learned-trained world using its own eye has no clear visual or
reward advantage over the matched worlds in this subset.

The frame strata, coverage probabilities and intervals are in
`run/behavior.json`. Same-cell reacquisition uses the known camera
translation and unchanged block type. Action and body labels
are aligned before and after the original transition.

## Where the time goes

The reference reproduces the pilot's actual selector on a saved
training carry. Timing uses three warmed real chunks and one
reset-heavy chunk, each with 16 streams and 64 new frames. Wall
times exclude the diagnostic forecast after the selection pass.
The stage intervals below are device-event spans in a separate
profile and may include launch gaps.

| Work per warm chunk | Reference | Native-layout eager |
|---|---:|---:|
| Physical look | 0.995 s | 0.740 s |
| Acquired glimpse commit | 0.994 s | 0.870 s |
| Percept fusion and Mamba | 0.821 s | 0.602 s |
| Score and sample the window | 0.028 s | 0.030 s |
| Encode the selected crop | 0.041 s | 0.043 s |
| Periphery, record, prefix, noise and transfer | 0.157 s | 0.156 s |

The small scorer accounts for about 1% of the reference time.
The eye's cost comes from running two world passes plus a
two-token recurrent update, sequentially for each frame.

## Exact savings

The native-layout implementation keeps the physical layer inputs
from the pre-look pass. It skips unused fine queries in that pass
and physical attention in the commit. It inserts the acquired
fine tokens in the original layout and stops commit at the last
temporal K/V projection. Keeping the original tensor shapes
matters. The nine-token-only variant changed 13 of 1,024 warm
sampled looks and 18 of 1,024 under resets. Fixed-width masking
in place of native grouping also changed some sampled looks.
Both are excluded from the chosen runtime. Use the fixed-segment
Mamba kernel with explicitly cleared reset lanes.

Capture the exact no-reset step. Use native-layout eager when
the full history is unavailable or a lane resets. The graph
executes 56, 47 and 60 of 64 decisions in the warm chunks and
37 in the reset-heavy chunk. One capture took 0.16 s. Keep crop
centers, indices and score weights resident for its lifetime and
cast from live world weights on replay.

| Execution | Warm look pass | Reset-heavy look pass | Normal world training update |
|---|---:|---:|---:|
| Native reference | 2.993 s | 3.779 s | 5.453 s |
| Skip unused look work, fixed Mamba | 2.449 s | 3.048 s | — |
| Native-layout eager | 2.360 s | 2.897 s | 4.755 s |
| CUDA graph with eager boundary fallback | **1.429 s** | **2.236 s** | **3.709 s** |

Warm look times average each chunk's three-run median. The
complete-update timing uses the normal optimizer loop and the
mean of updates two through five in matched five-step runs.
Reference and graph peak CUDA allocations are 3.069 and
3.142 GiB. The learned selection part of those measured world
updates goes from 3.285 to 1.523 s. This is a 32% reduction in
whole-update wall time on the tested Craftax shape.

Both the layout and graphed paths match the reference on all
4,096 sampled looks, the probability arrays, carried K/V,
Mamba state, forecast beliefs, record and a matched next-map
forecast, bitwise. After an in-place world weight change moved
native probabilities by up to 0.0104, the already captured
graph still matched the changed native computation on another
1,024 choices and the same state/forecast checks. The three
training timings share identical tape digests and initial
fixation histograms. Their trajectories differ after optimizer
updates. The same degree of divergence is present between two
native runs, so frozen-forward parity is reported separately.

The initial graph checks exposed host-to-device constants and
a released crop-center allocation. Both are fixed in the
verified path. An isolated update estimator ran out of memory
while retaining benchmarking state. Whole-update times instead
come from the functioning normal training runner.

## Reproduction

`behavior` and `water_example` are CPU modules in this package.
The figure shows a middle-ranked water case; boxes show modal
looks and the percentages give probability of covering the
marked tile. Run `bash run.sh eager`, `bash run.sh graph` and
`bash run.sh train <native|layout|graph> --output <fresh-name>`
inside this directory with an idle GPU. `summary` reads the
recorded exact profiles and training logs. The earlier split
and mask probes remain in `run/smoke.json`. No production
configuration or original checkpoint changed. This runtime is
verified for Craftax without place-memory hooks.
