# Prediction value as the eye's objective

A spatial scorer trained from two frozen prediction heads learns a
small visual advantage over the current Craftax chooser. It follows
visible moving hostiles more often than the chooser under common
sensory histories. Its prediction advantage over a strong fixed
look is unresolved. This is a candidate for testing, not a replacement
for the current eye.

## Objective and training

For each source scene, all 49 real sharp crops are tried separately.
The world predicts the actual next reward after the recorded motor
action and the pixels of an independently chosen next-frame crop.
Every source candidate is scored on the same future crop, true next
coarse conditioning, action, and sampled noise. The denoiser's
glimpse output is converted to pixel log score by its existing
decoder. There is no target dependent on the source gaze.

A shared 96-hidden-unit scorer reads only pre-look physical tokens
at the candidate center and pooled over its 3x3 footprint. It fits
the two score improvements over each source scene's mean across
sharp alternatives. Training scales are the TRAIN within-scene
RMS, 0.13637 reward nats and 0.01257 visual nats per RGB value.
These scales define a trade-off for this experiment. The reader
never sees the current sharp crop, realized motor action or later
targets. One existing physical pass and one crop suffice at test
time. The two fits share a recipe and differ in initialization.
The fit uses 673 requests over 64 TRAIN episodes and 251 over 24
VAL episodes. DEV contains 495 sites over 48 disjoint episodes,
including 384 regular sites and 114 negative next rewards. Three
negative sites are regular sites. The extra events shape training,
but remain separate from the natural test average. The 20% uniform
component matches the baseline. Temperature and all fixed windows
are selected on VAL. Entity labels appear only in evaluation.

## Forecasts

Values are changes in log score, higher is better. Intervals
resample physical episodes. The table uses seed 120501, with the
second seed reported below. The first fine estimate was the visual
training target. The full result uses fresh independent future
crop locations and noise, and the whole native glimpse sampler.
It still receives the real next coarse view before predicting fine
detail. Motor control remains recorded and the world stays frozen.

| Joint scorer, regular DEV | Against previous chooser | Against same frequencies shuffled | Against strong fixed joint look |
|---|---:|---:|---:|
| First call, original probes, nats/RGB value | +0.002247 [+0.001604, +0.002903] | +0.002006 [+0.001413, +0.002602] | +0.001218 [−0.000282, +0.002671] |
| First call, fresh probes, nats/RGB value | +0.001674 [+0.000836, +0.002547] | See full.json | +0.000645 [−0.000762, +0.002245] |
| Full sampler, fresh probes, nats/RGB value | +0.001038 [+0.000351, +0.001757] | +0.000823 [+0.000271, +0.001350] | −0.000385 [−0.001310, +0.000538] |
| Next reward, nats | −0.000279 [−0.002792, +0.003016] | −0.000334 [−0.002745, +0.002632] | −0.002064 [−0.004689, +0.000045] |

Seed 120502 gains +0.000926 nats/RGB [+0.000344, +0.001545]
with the full sampler against the chooser, and the same conclusion
holds against its shuffled frequencies and the fixed look.
In the 114 negative-reward cases the joint scorer gains +0.03590
nats [−0.00073, +0.07967] and +0.03986 [+0.00176, +0.08374]
against the chooser, with both intervals crossing zero against the
fixed joint look. The evidence is suggestive on negative outcomes
and weak on the natural mix. The reward-only scorer's chosen
temperature makes its policy nearly uniform. The visual-only
scorer keeps the visual benefit and worsens reward forecasts on the
negative cohort relative to the chooser (−0.03378 and −0.02763 nats).

Across regular DEV the correlation of predicted and measured
within-scene scores is 0.176 and 0.193 for vision, and 0.017 and
0.021 for reward. A chooser allowed to select using the *realized
future* gains 0.243 reward nats on the negative cohort, showing
headroom without establishing that it is predictable before a look.
The native full repeat reproduces pre-look features, source
episodes, targets and chooser probabilities at their intended
precision. It does not reproduce every reward number bitwise.
Mean absolute reward difference is 0.00235 nats and the maximum
is 0.12455. Reward results retain the original reading alongside
the repeat in full.json. The practical conclusion is the same
in both. The fine comparison is paired within the fresh run.

## Following in common sensory histories

64 frames per episode across four consecutive clips, 3,072
frames total, share literal prerecorded gaze history. Coverage is
the executed probability of including at least one eligible visible
entity. Moving-hostile follow-through tracks the simulator's mob
slot only when visible on adjacent frames and moving at most one
cell. Arrows contribute to coverage but not persistent identity.
Follow-through conditions on the policy's own first capture.
Reacquisition uses a common previous chooser capture, and
requires that the old crop misses the same entity after it moves.
Thus fixed-window persistence is a poor substitute for reacquisition.

| Policy | Any entity | Visible hostile | Following a hostile that moves in world | Reacquire a moving hostile after it leaves the previous crop |
|---|---:|---:|---:|---:|
| Uniform | 18.69% | 16.17% | 15.44% | 14.72% |
| Previous chooser | 38.90% | 29.75% | 31.31% | 32.99% |
| Strong fixed joint look | 21.85% | 20.40% | 55.23% | 29.44% |
| Visual score only | 15.85% | 14.34% | 15.92% | 12.79% |
| Joint scorer | 32.14% | 41.44% | 53.46% | 45.24% |
| Joint, frequencies shuffled in each episode | 19.93% | 19.22% | 19.72% | 17.82% |

Hostile coverage beats the chooser by 11.69 percentage points
[8.69, 14.73]. This is +16.17 by day and +9.76 by night. There
are 1,151 hostile-visible frames and 710 eligible world-moving
hostile pairs. The latter have 40.44 expected common anchored
capture-and-exit opportunities. Reacquisition beats the chooser by
12.25 points [6.38, 18.04] and the joint shuffled control by 27.43
[21.74, 32.41]. Seed 120502 gives 44.38% hostile coverage and
48.88% reacquisition. The prior chooser has higher broad entity
coverage. The joint scorer's reward component changes which
entities it looks at, even though outcome prediction is unresolved.
Neither policy was evaluated on eye-dependent accumulated histories
or different motor actions.

The illustrative panel is the middle-ranked clip across 65 eligible
clips by paired score, with the displayed transition selected by
the largest common chooser opportunity in that clip. The circles
show the same simulator slot and the text shows actual coverage
probability. The boxes display modal windows. Individual frames
still miss the threat.

## Cost and disposition

All alternatives are evaluated on a small frozen tape. They are
not needed at inference. At two fixed randomly selected training
looks per site, the original joint first-call visual gain against
the chooser shrinks to +0.00156 [+0.00057, +0.00256] and
+0.00066 [−0.00020, +0.00147]. This makes a sparse teacher
plausible and leaves its reliability unresolved at this sample size.
It does not price production training.

The experiment supports teaching a small pre-look scorer actual
forecast improvement and keeping its two contributions measurable.
The next policy proof requires consistent gains over a strong
fixed look and replay of each policy's accumulated sensory history.
We do not add an entity reward. Coverage, moving follow-through
and reacquisition can diagnose how a learned objective allocates
one crop under a fixed budget.

## Reproduction

Use the bounded GPU wrapper `run.sh` to build the three tapes.
Fit using the CPU `fit` module with and without `--pairs`.
After the fits, run `track.sh` and `run.sh --full` with an idle
GPU. Run `report` and `illustrate` on CPU. Peak observed CUDA
allocation was 2.0 GiB for scoring and 1.64 GiB for tracking.
No world weights, production recipes or existing runs were changed.
