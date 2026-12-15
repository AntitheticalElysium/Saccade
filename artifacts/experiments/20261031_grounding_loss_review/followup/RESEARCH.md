# What the loss literature does and does not establish

Read 2026-10-31 alongside the actual `saccade/model.py:pixel_nll` / `train.py:p1_losses` contracts.

- Stirn et al., AISTATS 2023, [Faithful Heteroscedastic Regression](https://proceedings.mlr.press/v206/stirn23a/stirn23a.pdf):
  replace the mean's gradients with squared-error gradients and block variance gradients into the shared trunk.
  The guarantee compares mean estimation with an equivalently expressive mean-only regression model. It does
  not guarantee a useful representation for a separately trained dynamics model, nuisance invariance, or world
  model improvement in this multi-objective architecture. Our implementation uses logistic scale fitting, an
  adaptation of the routing principle rather than their complete Gaussian theorem.
- Seitzer et al., ICLR 2022, [Heteroscedastic NLL pitfalls](https://arxiv.org/html/2203.09168), sections 3.2, 4.1-4.2:
  Gaussian NLL scales mean errors by inverse variance; large predicted variance can suppress difficult but
  important examples as well as genuine noise. Detached variance^beta interpolates the weighting. Beta=.5 was
  a useful empirical compromise in their experiments, not a theorem selecting it for this model.
- Ma et al., ICML 2024, [HarmonyDream](https://proceedings.mlr.press/v235/ma24o.html): both observation-dominated
  and reward-dominated representation learning can be limiting. Their learned scalar loss weights do not
  establish balanced gradients within the observation group, nor protect rare local events automatically.

Here the observation mean loss is discretized LOGISTIC NLL. The continuous logistic analogue has derivative
`tanh((mu-y)/(2*s))/s`; exact gradients in all tests come from the discretized implementation. The beta=.5
analogue tested here multiplies the mean's NLL by stop-gradient logistic scale `s`; logistic variance is
`pi^2*s^2/3`. The scale teacher itself remains the same detached faithful NLL in all short forks, so this is a
comparison of mean teaching, not a full reimplementation of the paper's variance-gradient rule.

There are two distinct meanings of uncertainty: fresh sensor noise in the CURRENT image used by TSP / reconstruction,
and physical randomness in FUTURE transitions learned by G1. Changing TSP's pixel loss changes how the encoder is
taught; it does not change the future diffusion objective or mechanically raise rare-event probabilities.

MSE does not inherently make a predictor chase an independent zero-mean noise target: the expected mean-gradient
cancels at the conditional mean. But our encoder reads the same noisy current image it is rewarded for reconstructing.
It can preserve observed nuisance to reduce that loss. Repeated renders at identical physical state measure whether
that happened; actual matched learning is needed to assign a route-level causal effect.

A less noise-sensitive peripheral representation need not have forgotten useful detail. Conversely, less noise
alone does not establish success: reduced semantic separation or poor generation could accompany it. Beta-NLL's
position-and-light dependent scale also cannot distinguish true nighttime noise from an important dark object
that the current model simply fails to recognize. Faithful fovea plus beta TSP is a plausible candidate; its
preservation of evidence, prediction and gaze generalization is an empirical question, not settled by the citation.

Two additional primary references clarify the noise question without choosing a new objective:
[Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf), section 2, derives squared-error
regression's conditional-mean property, including the condition required when replacing clean with noisy targets.
[Noise2Self](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf), proposition 1, needs conditional noise
independence plus a predictor that cannot read the target's own noisy coordinates to obtain its risk decomposition.
Neither licenses saying that MSE necessarily learns the current noise or necessarily removes it. Our TSP sees
pooled versions of the same target pixels, and reconstruction sees that same crop directly; those are not the
independent-measurement / blind-spot contracts. Craftax's night static also shifts mean appearance, so a noise-free
daytime render is not automatically the correct nighttime conditional mean. No training modification from either
paper is implemented in this investigation.
