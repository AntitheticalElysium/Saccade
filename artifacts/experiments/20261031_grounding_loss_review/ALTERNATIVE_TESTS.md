# Alternatives to a full overnight loss comparison

2026-10-31, research/design note only. None of the following new tests has been launched. Rechecked the current P1 loss routes and completed evidence before proposing them.

There are three different questions: (a) does the teacher encourage nuisance retention? (b) does nuisance influence or harm the existing model's physical forecasts? (c) would another teacher yield a better complete training trajectory? The completed short forks address (a) locally. These alternatives narrow (b) and the early part of (c); none promises the final nine-hour outcome.

## 1. Extend repeated renders through the whole frozen prediction loop

The completed renderer panel measures encoder sensitivity. Extend it to actual physical forecasts: replay fixed physical prefixes/actions, use independent natural renderer keys at the same actual light, rebuild percepts and belief, then sample the same next-step prediction with common diffusion seeds. Keep all weights fixed. Use valid coherent p/g/v percept triples and the model's own frame-to-frame update. Do not substitute one model's encoder into the other or average unrelated latent vectors. Changing a copied state's key must affect rendering ONLY; future physical transitions retain their original environment keys.

Read count/kind forecasts, counter/reward/termination probabilities and their physical scores against the exact fixed physical futures, not only latent distances. Report variation across renderer keys separately from variation across generator draws; average over input-selected held-out scenes. Include bright frames (identical renders, zero intervention effect expected) and a real physical change as an instrument sensitivity control. Read each checkpoint with its own qualified reader and report real-readout errors.

What it can show: noise is transmitted beyond encoding into model predictions, and whether forecasts at a fixed physical scene vary or degrade across natural noisy views. What it cannot show: every such dependence is mistaken (different noise realizations can genuinely hide different evidence), that more encoder variance is necessarily harmful, or that the historical loss caused that dependence. Compare physical bias/error as well as response variance; a constant wrong forecast must not win by being invariant.

## 2. Same MSE, independently re-rendered TSP mean target

Two matched short JOINT-training arms: unchanged faithful versus unchanged faithful formula with only the TSP mean's pixel target drawn from a second, independent render of the SAME current physical state at the SAME light. Inputs, fovea reconstruction, detached scale-fitting targets, other objectives, optimizer, data and budget stay common. Treat data preparation as simulator-assisted diagnosis, not a new label-free production recipe. Verify pixel alignment and that all physical state fields, HUD and mean viewing conditions agree. Log gradient norms, clipping and actual module updates; changing the target can still change optimization dose.

This isolates the particular benefit of copying the observed noise more directly than switching NLL/MSE weighting. For state S, input render X1 and independent target X2, let m(S)=E[X2|S]. Conditional independence yields E||f(X1)-X2||^2 = E||f(X1)-m(S)||^2 + E Var(X2|S). The expectation is over natural renderer draws; m(S) is expected NIGHT appearance, not a daytime image or necessarily a static-disabled render. With a finite-capacity network this identity does not force the encoder to drop noise, nor guarantee better future dynamics. The hypothesis is supported only if useful evidence survives, nuisance decreases AND held-out physical generation improves against the same-render control. A noise-only improvement is insufficient. A short null does not exclude a from-initialization effect.

Primary precedent: [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf), especially section 2 and Monte Carlo rendering. The squared-error conditional-mean argument transfers; their restoration results do not establish this joint world's outcome. [Noise2Self](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf) additionally clarifies why simply masking/averaging observations is not enough without the required independence/input-exclusion contract.

## 3. A fixed early-from-initialization comparison

P1-F's extra noise is already present at checkpoint 1 (completed CPU panel: mean dark variance original 0.000786 versus P1-F 0.026895). Therefore an alternative TSP teacher trained only to checkpoint 1 can test prevention of the EARLY representation difference at 10% of P1's frame budget, with the existing P1-F checkpoint 1 as the matched reference after source/RNG parity is verified. This is 2.56M frames / 2,500 native first-phase updates, not a smaller architecture or selectively sampled task. Fresh initialization/moments avoid the inherited-state limitation of the existing checkpoint-5 forks. Runtime must be profiled; extrapolating the measured 256-update forks is about an hour of training, plus preparation/readings, not a promised ETA.

Predeclare the endpoint. First determine whether physical-generation deficits are measurable above floor already at checkpoint 1. If they are not, this test can answer early nuisance formation but not prevention of a mature-model semantic regression. Preserve all negative readings; do not promote an early success to a full-training result or automatically extend the run after inspection.

[Critical Learning Periods in Deep Networks](https://arxiv.org/pdf/1711.08856) demonstrates that early data interventions can have effects late fine-tuning does not reverse in other networks. This is a reason to distinguish early versus late tests, not evidence that Saccade has the same critical period.

## Priority

For mechanism: the frozen whole-loop test, then the same-MSE independent-target paired test. For the actual alternative-loss decision: an early-from-initialization comparison is the closest cheaper test. These are alternatives with different estimands; running every one is not required. A full matched run remains the direct test of final recipe quality, and a beta replacement is still not the literal historical NLL counterfactual.

Why no cross-checkpoint latent swaps as decisive proof: [Zhang & Nanda](https://arxiv.org/html/2309.16042v2), sections 3 and 6, demonstrate that corruption method and out-of-distribution states can substantially change activation-patching conclusions in language models. The methodological caution transfers; their localization results do not establish this system's mechanism.
