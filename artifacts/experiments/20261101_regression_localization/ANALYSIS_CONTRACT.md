# Analysis clarification, 2026-11-01, before the full sampler results

The native sampler evaluator's initial Brier output is a plug-in score of the finite-future mean. Because a generated
percept is sampled, this score has an extra positive variance/K term. Report the unbiased fair Brier beside it:
`(mean(p)-y)^2 - sample_variance(p, ddof=1)/K`. This can be slightly negative in finite samples; do not truncate it.
Use the fair version for claims about Brier changes, with episode-cluster paired uncertainty. This is an analytic
Monte Carlo correction, not an outcome-dependent change to samples, cohorts, model selection or training.

Apply the correction uniformly to every world, gaze, sampler and class. Achievement-selected cohorts still do not
validate unconditional calibration. Reward/termination probabilities and their differences remain unchanged.
Reward NLL from finite sampled-percept mixtures is biased by log and is descriptive; it is not used as a solver gate.

Timeline endpoints/intervals were fixed in PLAN.md. Report all adjacent declared intervals and matched F/beta
differences, rather than selecting one favorable checkpoint. Interpret trajectory ordering as localization, not a
causal mediation test.
