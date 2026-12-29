# Does short credit teach the wrong confidence?

A bounded follow-up motivated by the clean-path failure of the joint estimate, before the other fits or the forecast recalibration are read. The unmodified movement-plus-image trial has a 27% clean loss penalty relative to the original addresses in the same history. Descriptive separation put 24.7 points of this on trust. Calibration of the frozen scalar history improved the mean physical likelihood but failed to preserve the two impaired regimes. Keep both failures.

## Mechanism to separate

An observation produces a positive amount of movement uncertainty. A forecast can be harmed by it up to a thousand frames later. The carry crosses a boundary every 64 frames. In the original trial an error on the far side of the boundary cannot teach the parameters which *issued* the old amounts. On a single 64-step update the old part of the cumulative sum can be large and the part that can receive a gradient can be small. This does not say which way that gradient points, how correlated repeated credit is, or whether the model needs it.

The [old writer experiment](../20261223_writer_credit/PLAN.md) has a similar calculation. [Tallec & Ollivier](https://arxiv.org/abs/1705.08209) discuss truncation bias. [Memformer's memory replay](https://arxiv.org/abs/2010.06891) recomputes a memory path. [Bellec et al.](https://www.nature.com/articles/s41467-020-17236-y) distinguish local traces and learning signals in recurrent networks. [Retroactive plasticity in hippocampal cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626806/) is evidence that biological credit can be delayed. None implies the particular retrospective derivative used here.

## A change to learning alone

The amount at i depends on its body features, the observed Mamba output and the spatial parameters at i. Cache a local derivative for each amount when issued. If L is a later loss and P_s the cumulative sum at s, the credit due to an old increment i is the sum of the gradients with respect to every P_s at s ≥ i. Reverse cumulative addition does that exactly. Combine with the saved derivative of each scalar at the original weights. Use the same data, schedule, initialization, starts and arithmetic as the joint fit. This creates no new teacher, no input to the live agent and no inference cost. In particular the Mamba states and the camera memories must stay the same before the intervention ever changes a weight.

This is an exact derivative on a **restricted** path. It differentiates the evidence-to-uncertainty projection at each old step with the original local inputs held constant. It does not retrospectively retrain a whole older Mamba computation, the optimizer or the position updates. Compare against a literal gradient to the sum of old parameter copies at fixed *and changing* weights. Check a known sparse pulse, a reset, bit equality of the forward, and the absence of any added path to unrelated parameters. The cue features are the same as in the ordinary fit. Never fit against the measured outcomes of either the rare-return or wall test.

1. Audit the gradient on TRAIN 20 with the final, frozen joint parameters. Old sensory inputs get the actual measured hidden states. Score movement likelihood on the same chronology and report the gradient of each block under local and full credit. Also fit the cheap local-estimator control with full credit and compare with the one already trained on precisely the same walks and seed under short credit. Keep the smoothed phase basis. This isolates the effect of the measurement objective, with no possibility of Mamba supplying a new cue.
2. Authorize an integrated training comparison in this experiment only when a material missing derivative is established (median magnitude at least 10% of the whole gradient during blocks after the first) and the code agrees with the literal derivative. The visual term can cause a different result from the control. Compare to the fitted joint arm under the locked profile, weighting and duration. If the check fails, record that. If a new implementation needs a change to the forward pass, stop this comparison.
3. Judge by a reduction in the joint fit's **accurate-motion** long-return penalty, measured on identical walks under the two policies' individual histories. To favor the change, require the entire paired interval below the joint error under accurate motion, and less than 5% additional error at both drift levels. Also preserve the original clean guard against the parent, rewards and ordinary-frame checks before discussing any adoption. If the issue is delayed confidence, the shift in behavior should be strongest under the confidence intervention. A change to calibration alone cannot establish an improvement to spatial understanding.

One alternative after this test, where the cost of storing traces is excessive, would be to compute uncertainties on demand from the existing recordings. Recomputing the forward under new weights is a different experiment, so it is not included in this contrast.

### Local checks first

The derivative of the sum of old detached weight copies agrees with the local calculation to 4 parts in 10¹⁶ in double precision and 2.4 parts in 10⁷ in single precision, including a case where each past block had different weights. A signed pulse affecting only one interval also matches. [Algebra](eligible29.py) · [Errors](eligibility_math.json). The [real two-block comparison](delayed_exact.py) on the processor compared three paths through AP1.6, using the actual forward terms, scalar gradients and optimizer. Ordinary truncation, local traces and a real graph through a copy of the earlier parameters agreed bitwise on the forward terms, Mamba gradients and all other parameters before applying the first changed update. The corrected gradient differed from the literal one by 7.8 × 10⁻⁸. [Exactness](delayed_exact_cpu.json) · [Group restart](delayed_resume_cpu.json).

[Second fit of the development control](local_delay.py), with the extra gradient to the scalar confidence emissions only. Identical settings, source digests and exposures. The long comparisons are older than 64 steps on 24 TRAIN 20 walks. These fits omit the general belief and visual teaching entirely.

| Position error in cm | Seed | Ordinary truncation | Credit across 64-step boundaries |
|---|---:|---:|---:|
| Accurate | 1381 | 1.00 | 0.68 |
| Accurate | 2227 | 0.94 | 0.62 |
| Mild drift | 1381 | 33.87 | 34.79 |
| Mild drift | 2227 | 33.91 | 34.20 |
| Severe drift | 1381 | 132.47 | 135.44 |
| Severe drift | 2227 | 132.19 | 136.28 |

The small improvement on accurate motion consistently came with a loss under drift. The intended 95% coverage for mild motion actually *fell* from 82.2% to 71.1% for seed 1381 and from 89.5% to 88.8% for seed 2227. [1381](period_owed_1381.json) · [2227](period_owed_2227.json) · [Original estimators](DEVELOPMENT.md). This is reason to test the net effect under the actual losses if the missing-gradient criterion holds. It cannot justify a change to Saccade.

### How much gradient is missing?

[Real history test](credit_probe.py) · [Data by walk, sensor and block](credit_probe.json). Use the trained joint head under its actual measured input. Hold each earlier belief and displacement fixed. Within each sensor there are 24 walks × 14 blocks with at least one earlier block. Each row compares the derivative of *one 64-step movement loss* to that projection when its earlier contributions are detached and when their credit is included. The key number is the norm of the difference divided by the norm of the full gradient. This is neither a fraction of information nor an estimate of improvement. It can exceed 100%.

| Sensor | Median missing norm / full norm | Cosine between truncated and full, median | Cosine, 10th percentile |
|---|---:|---:|---:|
| Accurate | 84.4% | .874 | .651 |
| Mild drift | 85.5% | .873 | −.609 |
| Severe drift | 83.2% | .948 | −.593 |

The pooled median is 84.24%, above 10%. The missing derivative often points in roughly the same direction as the existing one, so it need not change learning much with an adaptive optimizer. On some blocks it opposes the shorter signal. Recomputed emissions on these 72 histories were identical. On six actual long streams, at steps 128, 512 and 960, the maximum relative error against a literal derivative was 0.000020. The difference is numerical. In the smaller two-block check with an intervening optimizer update, the CUDA forward, unrelated gradients, and first step matched exactly, with 1.0 × 10⁻⁷ relative discrepancy in the corrected gradient. The [device check](delayed_exact_cuda.json) and [resume test](delayed_resume_cuda.json) passed. These are the predeclared conditions for one matched continuation. See [its only change](delay29.py) and the [manifest](deferred.json).

### Integrated result

[Matched effects](matched_delay.json) · [Cost and gradient directions](audit_delay.json) · [Location and confidence separately](separation_deferred-joint.json) · [Protection](guard_deferred-joint.json). The aligned exposure, initial forward and saved optimizer path were retained. Every re-created confidence emission equaled the forward value. The extra derivative norm per microbatch averaged 0.01364 after loss scaling. Measured group time was 37.48 min versus 37.35 min for the short derivative. The extra traces exist during training only.

**Mechanism passes, overall criteria fail.** Against the combined fit with the usual 64-step truncation, the additional path changed long-return error by +1.41% [0.35,2.66] under severe drift, −0.90% [−2.45,+0.69] under mild drift and −8.09% [−10.88,−5.50] on accurate motion. This cleared the predeclared accurate-motion benefit with less than 5% harm on the other two. The increase under severe drift is small and statistically resolved. On clean-motion returns the contribution of the confidence term to excess over original addresses on the same history fell from 24.69 to 14.93 points, whereas the position term changed from 2.53 to 1.95. These are two independently formed decompositions, one per model, and do not sum to the between-model comparison.

Clean long returns remained 22.86% [17.15,29.79] worse than unmodified AP1.6. Ordinary clean error was 7.95% [4.19,13.14] worse. Reward cost still more than doubled. The existence of a useful delayed gradient does not settle the design of the posterior. This diagnostic does not establish that the agent needs general replay.
