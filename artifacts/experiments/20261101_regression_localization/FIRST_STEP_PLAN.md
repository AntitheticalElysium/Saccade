# First-denoising-input separation, declared after FIELD and before these measurements

FIELD: beta's deterministic bright wake score is ~.83 on real-noised high-sigma inputs, versus .54 after production
sampling. The stay-asleep score is near its real reference on real-noised inputs but ~.48 in production. Distinguish
the first input regime from later integration, without changing any weight, objective, action, history or query.

Same frozen worlds, policies, context lists and independent linear reader as FIELD. Four noise draws per prefix.
At the exact production first sigma_hat (5*(1+1/3)), compare ONE denoiser evaluation on:
(a) real successor + sigma_hat * epsilon (training-type input),
(b) sigma_hat * epsilon (the production first-input marginal).
Use the same epsilon for both. Both complete p/g/v tuples stay together; no component swap. Production's initial
sigma_max noise plus independent churn noise is marginally the Gaussian in (b).

Read raw and clamped outputs with FIELD's fixed linear awake functional. Measure the raw-input projection onto
the last real map-periphery direction, with its Gaussian noise SD sigma_hat, to quantify a train/init mean shift.
No claim that distribution shift alone proves failure: diffusion deliberately approximates its terminal marginal.

A large output difference at fixed conditioning localizes part of the observed gap to the first input regime;
it does not prove that the model should ignore every noised input, uniquely identify historical TSP causality,
or demonstrate that starting from a real/previous frame is a valid generative fix. Real successor input contains
future information; it is an instrument, never an admissible imagination input or proposed repair.
