# The learned eye with its own sensory history

The learned eye has a reproducible visual and hostile-following
advantage over the old chooser. The strongest tested fixed visual
window still forecasts fine pixels better. The gate for promoting
the joint eye to the long fine-tune does not pass.

## Replay contract

We used the same frozen Craftax world (checkpoint SHA-256
19b41fa60626853128816bbf7fc2744c3b1a3a3c3ae3df54875b603657a21d75)
and both previously fitted score heads. No weights or inference
temperatures changed. After a common real warm history, each policy's
actual sampled sharp crop updates its own Mamba carry and its
denoiser cache. The record still receives the common real coarse
image. All motor commands and simulator outcomes are recorded and
shared. No policy gets target images or its current sharp crop
before deciding where to look. In the smoke, replacing current
fine inputs left pre-look features bitwise unchanged. All policies'
first features are also checked before their histories split.

Calibration used 24 other TRAIN episodes and 64 steps per episode.
The static shortlist contains windows 6, 13, 24, 38 and 42.
The center (24) wins conditional visual score on this calibration
replay, and window 6 wins next-reward NLL. Both are tested with a
20% random floor just like the learned scorer and the chooser.
The CAL episodes are disjoint from the scorer's earlier train,
validation and DEV episodes. Natural and event episodes are both
fresh and disjoint from each other and the original DEV panel.
Natural has 64 episodes × 128 successive decisions (8,192).
Event replay has 64 episodes × 40 successive decisions (2,560)
with one known negative anchor in each clip. The event labels
choose evaluation examples only.

## Prediction

Higher paired gain is better. Intervals are 95% episode resamples.
The primary visual measure uses the full native glimpse sampler
with the same real next periphery and lighting across all arms.
Its 2,048 regular probes are two independent uniform target
windows/noise draws at each of 1,024 test decisions. Those targets
never steer the tested policy. The blind map test scores the first
physical shortcut estimate from noise before the next observation.

| Natural replay, gain over baseline | Head A | Head B |
|---|---:|---:|
| Visual vs old chooser (nats/RGB) | +0.002205 [+0.001509, +0.002947] | +0.001474 [+0.000892, +0.002088] |
| Visual vs calibrated center (nats/RGB) | −0.000749 [−0.001736, +0.000217] | −0.001480 [−0.002366, −0.000648] |
| Reward vs old chooser (nats) | −0.000337 [−0.001904, +0.001252] | −0.000061 [−0.002011, +0.001883] |
| Reward vs calibrated center (nats) | −0.001377 [−0.003487, +0.000738] | −0.001100 [−0.003115, +0.000986] |
| Reward vs reward-calibrated fixed window (nats) | +0.001945 [+0.000014, +0.003959] | +0.002221 [+0.000291, +0.004204] |
| Reward vs old chooser, 80 natural negative rewards only (nats) | +0.08019 [+0.01625, +0.14936] | +0.07216 [+0.00654, +0.14186] |
| Reward vs old chooser, 64 independent event anchors (nats) | +0.06657 [−0.03042, +0.17469] | +0.04382 [−0.01972, +0.11874] |

Both independent regular probe draws favor either learned head
over the chooser. On the second half of the clip head A retains
+0.001298 [+0.000509, +0.002076] nats/RGB. For head B the
late estimate is +0.000341 [−0.000311, +0.001034]. The visual
advantage over the chooser is smaller after the initial period.
There is no corresponding reliable change in blind coarse-map
error. Negative-event log loss improves in the natural cohort,
but neither candidate clearly improves reward forecasting against
the center on either cohort. The binary sign target independently
finds a negative-event gain and a small cost on other frames.
On natural nonnegative frames mean predicted negative probability
rises from 0.485% to 0.522–0.523%. The aggregate binary log
score remains unresolved for both heads. Better event scores
alone are not evidence of a better calibrated overall forecast.

## Tracking and spatial controls

Hostile coverage is the probability of a crop containing at least
one visible hostile. Reacquisition conditions on the old chooser's
actual previous crop having captured a moving hostile which now
lies outside that crop. The identity is a persistent, visible
simulator slot with a plausible adjacent move. There are 2,590
hostile-visible frames, 1,440 moving hostile pairs and 110 common
capture-and-exit opportunities in natural replay.

| Natural replay | Any visible entity covered | Hostile covered | Reacquire a moving hostile |
|---|---:|---:|---:|
| Uniform | 20.81% | 15.54% | 14.51% |
| Old chooser | 45.33% | 33.27% | 35.77% |
| Calibrated center | 27.07% | 20.71% | 28.36% |
| Joint A | 35.40% | 47.04% | 58.48% |
| Joint B | 38.54% | 52.13% | 61.47% |

The paired reacquisition gains over the chooser are +22.71
[+15.75, +28.56] and +25.70 [+19.58, +31.21] percentage points.
Actual sampled success on those same opportunities is 45.45% for
the chooser and 63.64% and 66.36% for the candidates. For both
scorers, the advantage in hostile coverage persists late and in
the dark. Both cover fewer non-hostile-inclusive scenes than
the old chooser. Each uses all 49 modal windows on some frames,
and their largest marginal window in the latter half has only
4.02% or 3.44% probability. Neither collapses to one spot.

Frame-shuffling joint A's policy within each episode and light
band preserves its marginal gaze distribution exactly. The
shuffled eye gathers its own observations while replaying those
distributions. The aligned eye wins visual score by +0.01034
[+0.00905, +0.01166] nats/RGB and reacquisition by +36.04
[+29.77, +42.15] percentage points. The temporal-shift control
tests whether simply maintaining the sequence's dwell and motion
pattern accounts for this result. Half-rotating the realized looks
and policy distributions within each contiguous illumination run
preserves all gaze counts and 97.74% of adjacent source pairs.
This eye changes windows on 88.45% of steps versus 88.29% for
aligned joint A. Its hostile reacquisition falls to 13.91%.
Aligned joint A holds +44.56 [+37.85, +50.89] percentage points
over this control, and +0.01105 [+0.00968, +0.01246] nats/RGB
in visual score. The advantage survives preserving the temporal
sequence while shifting it away from the scene.

Uniform sampling over all 49 legal target windows gives central
cells more opportunities to be scored. A separate replay uses
the exact same realized looks and fresh target probes from nine
disjoint windows covering the entire screen. It gives each cell
the same weight in expectation. Center's advantage persists.
All repeated reward scores are bitwise identical on this playback,
and the recorded looks and probability distributions match exactly.
Head A is −0.001186 [−0.002099, −0.000274] nats/RGB versus the
center, and head B is −0.001162 [−0.002018, −0.000280]. Both
still beat the old chooser by about +0.0014 nats/RGB. The
original probes disjoint from the center also favor the center
policy, so the result is not driven by scoring the exact crop
which the fixed baseline habitually acquires.

## Implication

Keep the learned design. The new evidence identifies value in
which scenes it chooses where to look, and a task-facing advantage
when threats move. The frozen scorer has not met the visual
comparison against a strong fixed look, even when equalizing
the score's spatial support. That prevents a claim that the
joint eye is already a better general predictor. A small
matched fine-tune would answer a co-adaptation question, not
confirm this benchmark's missing visual result. The old chooser
and the calibrated center should both remain controls if that
question is tested, with equal budgets and predeclared stopping
readings.

## Reproduction

From the root, the capped idle-GPU wrapper `run.sh` runs smoke,
CAL, natural, event and shuffle. Then run `run.sh tiles` and
`run.sh lagged` serially, and `analyse` on CPU. The main
service finished in about 6.2 minutes, with 3.2 GiB host peak
and 2.0 GiB CUDA allocation. The tiles and lagged services took
82 and 78 seconds. No training or production changes were made.
