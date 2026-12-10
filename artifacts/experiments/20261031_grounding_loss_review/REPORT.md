# Grounding loss, noise sensitivity and the regression hypothesis

2026-10-31. Frozen P1 world 1 and P1-F checkpoint 10. `PLAN.md` preceded these measurements. No optimizer steps,
checkpoint changes or canonical-source edits. The tests isolate immediate objective effects and current sensor
sensitivity, not the historical training cause of the map regression.

## Contract correction

TSP predicts the CURRENT crop from the CURRENT periphery, lighting and predicted belief. Reconstruction predicts
that current crop from its own glimpse tokens. Neither is the stochastic next-state generator. The change to
faithful replaces both mean losses with MSE and trains the shared scale on detached means and detached lighting.
The dynamics denoising objective and its stochastic sampler remain the same recipe, although their learned inputs,
targets and weights can of course change through joint training.

Thus "faithful predicts uncertain events more" needs separating:

- It removes learned-scale attenuation of the pixel mean's training signal. Noisy/unresolved current-frame details
  can gain relative influence, and current input pixels themselves contain sensor noise the encoder may preserve.
- It does not directly increase the probability of rare stochastic future events, introduce a new chance model,
  or change how the denoiser is scored. Those claims require separate generated-outcome measurements.
- Irreducible zero-mean target noise increases stochastic gradient variance; its expected MSE mean-gradient cancels
  at the correct conditional mean. It does not automatically force the mean to predict a particular noise draw.
  Our encoder also reads the noisy current image, making preservation of some current noise a different possibility.

Our NLL is discretized logistic, not the Gaussian used in Seitzer's inverse-variance derivation. For the continuous
logistic analogue, dL/dmu = tanh((mu-y)/(2s))/s: near zero error it is approximately (mu-y)/(2s^2), and at large
error it saturates at +/-1/s. The exact discretized implementation is used in every measurement below. Gaussian
1/variance weighting is useful intuition, not the exact formula for this code.

## Controlled measurements

Four physical simulator states from the preselected shortcut diagnostic (wood/drink, appearance/increment) were
rendered at light levels 1.0 and 0.08, with 16 independent `state_rng` keys at each light. Only the renderer was
called after these changes. All other simulator fields stayed fixed. Day frames were pixel-identical over keys;
HUD pixels were pixel-identical across the nighttime noise draws. Actual renderer code applies random static to
map pixels with a position/light-dependent intensity, so this changes sensor noise without changing entities,
terrain or counters. These are controlled relighting cases, not an estimate over natural day/night episodes.

At each frozen model, the same images, fixation (5,4), weights and real-prefix belief were scored with (a) full NLL,
(b) NLL with scale detached, and (c) faithful mean MSE. TSP's belief condition was detached, so gradients cover the
direct current-frame path only. The raw periphery/fovea/lighting parameter gradients and variance over noise draws
were recorded separately, without harmonisation, clipping or optimizer updates.

### Immediate loss effect: nighttime residuals gain relative mean-training pressure

At identical P1-F weights, each scene's nighttime/daytime mean absolute gradient at the TSP pixel mean was:

| Scene | NLL | MSE |
|---|---:|---:|
| 0 | 0.326 | 4.870 |
| 1 | 0.466 | 5.344 |
| 2 | 0.483 | 3.317 |
| 3 | 0.619 | 2.873 |

These compare ratios WITHIN an objective, avoiding treating NLL and squared-error units as interchangeable. At the
same model state, NLL gives less mean-gradient magnitude to these night renders than their day renders; MSE gives
more. Reconstruction exhibits the same direction. The original P1 also shows the expected reweighting in most cases,
with one poorly fitted daytime TSP case as an exception. Raw parameter-gradient magnitude is often much smaller
under MSE than under NLL, despite this relative night emphasis: weaker total pixel teaching and stronger relative
emphasis on noisy pixels can coexist.

This is a direct objective-induced effect, not proof it caused P1-F's learned representation or generation regression.
Gradient magnitude includes residual fit, Jacobians and current model state. It is not an optimizer-update share.

### Current representation effect: P1-F's periphery is more sensitive to fresh night static

Post-normalization latent variance per scalar, averaged over noise draws and the four fixed scenes:

| Percept | Original P1 | P1-F | P1-F / original |
|---|---:|---:|---:|
| Map periphery | 0.006167 | 0.043607 | **7.07** |
| Map glimpse | 0.000863 | 0.000932 | 1.08 |
| Lighting | 0.00000685 | 0.00000246 | 0.36 |

The periphery increase is present in all four scenes (roughly 6.7-7.6x in variance). RMS sensitivity is approximately
2.66x, not 7x. Day token variance is zero in both models, providing the deterministic control. P1-F's fovea does not
show a comparable increase in this assay, so a blanket claim that the entire fovea now encodes far more noise is
unsupported. The result points toward investigating the periphery/TSP side specifically, while not isolating TSP
from all other training causes.

Because noisy percept tokens are also dynamics targets, higher noise sensitivity supplies a concrete candidate for
harder next-latent prediction. It does not establish that the representation is globally worse (entity readability
and counter geometry improved) or that noise sensitivity accounts for movement and skeleton-count deficits.

### Scale gradients and module attribution

Detaching scale changes only the lighting encoder's direct NLL gradient in this architecture: the scale reads
lighting and a position embedding, while the mean reads TSP/reconstruction features. The full-NLL and mean-only-NLL
gradients at the mean are identical, as required. The lighting contribution can differ substantially between the
two routes. Thus pooled encoder norms conceal distinct effects on periphery, fovea and lighting. Faithful removed
both uncertainty-dependent mean weighting and the scale-fitting path into shared lighting parameters.

The per-draw gradients, common gradient norm and noise variance fractions are in `results.json`. They do not show
a uniform increase of gradient-noise fraction under MSE in every case; the conclusion is relative reweighting and
measured representation sensitivity, not universal noisy-gradient domination.

## What can be tested without a full P1 repeat?

1. **Immediate loss effect:** the paired, same-checkpoint objective swaps above establish what the change does
   locally. Repeating module/route measurements at earlier saved checkpoints would locate when that balance changed.
2. **Representation sensitivity:** fixed-world repeated renders separate visual nuisance from entity/terrain change.
   This already identifies a substantial periphery difference in the tested states. A broader held-out panel and
   predictability checks can test how general and decision-relevant it is.
3. **A bounded causal learning test:** from a shared early checkpoint and data/RNG state, compare TSP-only,
   reconstruction-only and combined objective changes with their unchanged control, using the real learned loop.
   Keep fixation schedule fixed. To separate objective form from dose, an optimizer-aware magnitude control can be
   declared separately; a raw gradient rescaling is not automatically a matched Adam update. Read held-out noise
   sensitivity, one-step semantics and generation, not just each objective's own training loss. This tests a local
   learning mechanism at a fixed budget; a short-run null cannot rule out a full-training effect.

No such learning comparison was launched here. A full faithful-only run would test a broader recipe question, but
is not necessary to measure every mechanism and would not by itself separate TSP from reconstruction, both of which
were changed.

## Relation to the other failures

The TSP/grounding-loss change is a plausible contributor to the new broad regression. Two possible mechanisms
should remain separate: reduced overall pixel teaching relative to reward/change supervision, and increased
representation of sensor nuisance after removing scale-dependent attenuation.

The controlled shortcut experiment independently established current-fixation dependence of physical counter
predictions. This noise test does not explain that gate or show that changing TSP alone removes it. Both issues
may interact during training. Minority-event and sampling deficits already existed in original P1, so the faithful
change cannot be their original cause. Their exact mechanism in P1-F still requires checking rather than importing
every earlier diagnosis unchanged.

## Qualifications to Claude's harmoniser explanation

- The logged weights and route norms support a substantial change in the training balance. Percentages of summed
  gradient norms are not percentages of the actual update: directions/cancellation, Adam moments and clipping matter.
- Rate-limited adaptation is plausible from the trajectories, but "at most sum of learning rates" is not a general
  hard bound on Adam parameter displacement, nor is gradient-scale invariance exact for changing weights, epsilon
  and coupled clipping. Those approximations do not establish that the harmoniser was irrelevant.
- Grounding balance is a consequence of the loss change, not an independently isolated third intervention.

Sources read: [Faithful regression](https://proceedings.mlr.press/v206/stirn23a/stirn23a.pdf),
[heteroscedastic NLL pitfalls](https://arxiv.org/html/2203.09168),
[HarmonyDream](https://proceedings.mlr.press/v235/ma24o.html). Their mechanisms motivate these tests; none proves the
cause of this project's regressions.


## Subsequent bounded learning follow-up (2026-10-31)

The next user-authorized pass is now complete: [followup/REPORT.md](followup/REPORT.md).
It broadens the fixed-world panel and runs six matched short full-M0 continuations, separating TSP and
reconstruction mean teachers, the user-proposed beta hybrid, and an initial-dose control. The frozen-only
scope above describes the earlier pass; the follow-up contains the actual local learning evidence and limits.
No full P1 run or canonical recipe change was made.
