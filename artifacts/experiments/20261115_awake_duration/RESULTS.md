# Observation duration and the awake clocks

The awake timers are visible in observation history and remain nearly
unreadable in F6's predicted belief. This experiment asks whether an
explicit record of local appearance duration is enough for a
label-free next-observation predictor to anticipate their changes.

## Method

One shared LightGBM classifier predicts whether a coarse patch's
observed appearance changes on the next frame. Training uses ordinary
frame transitions and all 81 patch positions, with neither position
indices nor simulator event labels in the classifier. The training set
contains 1,152,000 patch transitions sampled uniformly within each of 480
random training episodes, with an equal per-episode cap. 58.30% change.
The input comprises the current coarse 3 × 3 RGB patch, the known
action, episode step, current pooled frame luminance and seven recent
local difference summaries. The arms use the same architecture, draws
and fit budget. They add the same duration statistic with either an
eight-frame cap or history back to episode start. The feature for an
origin is computed before its successor. Repeated appearances track
consecutive runs regardless of location, content or action class.

We repeated the comparison with two matching keys. The first uses exact
coarse RGB equality. The second maps each patch channel's minimum and
maximum to 0 and 8 and rounds intermediate values into that range.
This removes a uniform affine intensity change without clipping up to
the precision of the input and key. Both variants keep their raw
visual-change training target. The storage and hazard construction follow
the explicit-duration idea in semi-Markov models. The fitted predictor
here is a simple diagnostic and uses no latent-state inference.

Held-out episode fold 4, 201 DEV episodes. Only the evaluation slices and
exact-history banks use the simulator's resource and sleep labels.
“Post-sleep, steady” selects awake origins after a prior sleep with
at least eight unchanged coarse appearances. This selection uses the
duration key of the variant. AP and log-loss use resource drops as
the evaluation outcomes for these rows. The predictor itself trained
on patch changes of any kind. Intervals resample held-out episodes or
source scenes for paired comparisons.

## Results

| Post-sleep, steady | Rows / drops | Raw key AP, cap → elapsed | Normalized key AP, cap → elapsed | Normalized KL / log-loss gain, nats per origin |
| --- | ---: | ---: | ---: | ---: |
| Food | 25,650 / 1,267 | .120 → .621 | .128 → .603 | .08970 [.08591, .09291] |
| Drink | 21,120 / 1,439 | .113 → .641 | .151 → .675 | .11965 [.11561, .12367] |
| Awake energy | 27,475 / 981 | .038 → .947 | .039 → .954 | .11459 [.11157, .11773] |

On those normalized-key cohorts the generic visual-change target
covers every labeled drop. Of visual changes, 88.1%, 86.8%, and 100%
are food, drink, and awake energy drops respectively. The sampled
120,000-patch screen-wide check on 40 held-out episodes puts
normalized-key log loss at .08713 → .08425. Among 29,365 already
persistent patches it goes .08733 → .07626.

On the 24 hunger and 32 awake-energy exact-history pairs, the capped
arm has identical features across branches. Full duration differs in
every pair. The normalized arm gives mean change probability
.2281 vs .0048 for food and .4222 vs .0121 for energy (due / delayed),
with the desired sign on 24/24 and 32/32. The score on these pairs
does not establish calibration or a corpus prevalence.

A single +3/255 clipped brightness pulse nine frames before the
prediction origin cannot affect the eight-frame input. It resets
exact RGB duration in every one of those 56 pairs, making the predictions
identical across the due and delayed branches. The normalized key
keeps both predictions unchanged in every pair. This tests one
brightness perturbation on these banks. Natural lighting, scene motion
and generated-token corruption can still limit matching.

## Implications for Saccade

The missing predictive variable is accessible from ordinary coarse
observations before global mixing. Its explicit retention is sufficient
to recover substantial timing skill under a generic visual objective.
This does not isolate how much of F6's training failure came from
registration, temporal credit assignment, or competition in the loss.
Awake-energy reset readability drops markedly from mixer input to the
recurrent output in F6/F6.1, and food reset readability is already weak at
the mixer input. The duration feature bypasses both dependencies.

The candidate is a local appearance key and elapsed-time state carried
alongside existing spatial tokens, conditioned by the next-percept
predictor. All persistent locations use the same rule. The production
blocker is obtaining a reliable common appearance key on observed and
generated tokens. This controlled experiment reads real coarse pixels.
It supplies no evidence yet that the generator uses the state or that
it survives recursive imagination. The same statistic makes smaller
gains on sleep and recovery, so it should complement existing belief
supervision. The archive contains no changes to training or sampling.

## Reproduction

Run from the repository root with CPU PyTorch and LightGBM. Use separate
scratch directories for the two feature caches.

```sh
.venv/bin/python -m artifacts.experiments.20261115_awake_duration.audit --out /tmp/duration_raw
.venv/bin/python -m artifacts.experiments.20261115_awake_duration.audit --normalized --out /tmp/duration_normalized
.venv/bin/python -m artifacts.experiments.20261115_awake_duration.foil /tmp/duration_raw /tmp/duration_normalized
.venv/bin/python -m artifacts.experiments.20261115_awake_duration.general /tmp/duration_raw /tmp/duration_normalized
```

The foil instrument checks coarse pooling against Saccade's PyTorch
adaptive pooling on an independent synthetic batch. Saved measurements
are in results.json.
