# Terminal-noise sampler test, declared after first-step localization

First-step result: beta's awake linear score at sigma_hat6.667 is ~.83 for a real-noised deterministic-wake target,
but ~.53 from a pure-noise initialization; on stay-asleep contexts it changes ~-.02 -> .49. Same conditioning and
noise draws. This localizes an input-regime dependency, not a proof of a particular training cause.

Test a prospective inference repair without training. Frozen beta checkpoint 10, guided native history/query policy,
exact FIELD wake9/stay8 contexts plus D1 random512 and risky256 contexts. K=4 production futures per prefix. Native
reward/termination distributions, exact reward-marginal death, independent linear awake score (bright controls only),
checkpoint-bound S1 entity reader, and first-step awake score. Real percept/recorded-outcome references included.

Algorithms, all reported: production (sigma_max5, Euler3, churn1); numerical control (sigma_max5, Euler32, churn0);
terminal-noise treatment (sigma_max20, Euler32, churn0); declared practical candidate (sigma_max20, Euler8, churn0).
Keep rho7, sigma_min.002, context_sigma.1 and every network/head unchanged. With churn0 no evaluation exceeds20,
the native training cap. Common contexts/seeds. This changes a complete sampling schedule, not only its initial
Gaussian, so a success identifies a useful sampler repair, not unique attribution to the initial draw.

Instrumentation only reads outputs of native sampling/denoised functions. On a small deterministic-wake batch,
verify hooked and unhooked production outputs agree before full collection. No future frame is supplied to sampling.

Interpretations: recovery of wake9 AND stay8 plus no broad random/risky or count deterioration supports an inference
repair candidate. More wake recall accompanied by premature wakes/false rewards is not a repair. No recovery rejects
these specified schedules only; do not declare diffusion generally incapable or use real-target starts as a fix.
Fair Brier and paired episode intervals as ANALYSIS_CONTRACT. One-step evidence does not establish recursion/actor
performance. End this bounded test before recommending any new full training run.
