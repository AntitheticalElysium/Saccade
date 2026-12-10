# Matched runtime comparison and finite-ensemble control clarification

Declared before computing the amended comparisons. Preserve all original protocol results and failed attempts.

## Matched teacher / recursive execution

D's teacher predictions pass exact equality against the historical cache on all200roots. The first stochastic IC batch still differs slightly (max0.0078125) after matching `no_grad` and original parameter flags. We have not established its internal cause and will not relax the cache equality check. A new, separately named matched execution runs teacher and self-fed predictions together, with identical action alignment, context length15, native full forward calls and Gaussian/Gumbel draws. Their depth1 outputs must be bit-identical on every root. This is the separating comparison for generated-input dependence. Historical predictions remain the inputs to the original CPU trajectory assessment; record their first-step numerical/readout differences separately. Regenerating these core trajectories is justified by this specific unresolved execution mismatch, not a new candidate search.

## Temporal control estimand

The declared off-diagonal energy estimator is appropriate for independent model samples when estimating the model distribution's score. A depthwise permutation of a finite ensemble introduces dependence between its newly assembled paths, so its off-diagonal score difference alone should not be promoted to a population coherence conclusion.

Add a separate exact **finite empirical forecast** comparison: both the native8paths and their declared depthwise permutation define uniform8-point forecast distributions. Evaluate their energy scores with the full V-statistic spread, including the zero diagonal and denominator M². This needs no sample-independence assumption. Their per-depth distributions remain identical. The comparison describes the two finite forecasts on this opened panel; it still cannot prove physical trajectory validity or the true model's temporal calibration. Keep the originally declared off-diagonal result visible and report both, regardless of sign. No result is used to tune a model or policy.
