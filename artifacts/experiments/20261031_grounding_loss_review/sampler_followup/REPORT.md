# Frozen sampler factorial: results

2026-10-31. Two frozen checkpoint-10 models; uniform gaze; first 150 dev episodes; 256 input-selected count contexts (512 futures, 89 episode clusters), 128 input-defined free-movement contexts (256 futures, 59 clusters). Completed in 160.0 seconds. Both models passed exact production parity in both panels.

No learned-model, optimizer or canonical-code changes. Context IDs, Gaussian starts and context-noise draws match across algorithms/models. Different churn schedules inject different additional noise. Results are conditional on these two trained checkpoints; no world-seed interval.

## w1_random

Frozen reader real-cell kind accuracy 0.9976. Counts per real frame (reader / simulator): zombies 0.492 / 0.527, cows 0.480 / 0.523, skeletons 0.133 / 0.152, arrows 0.086 / 0.098. The high pooled accuracy includes mostly background; the per-kind count misses remain explicit.

Recorded movement functional 0.9414 [0.9216, 0.9589]. This is a linear projection in this model's token coordinates, NOT a probability or a calibrated physical movement reader.

| Sampler | Zombies | Cows | Skeletons | Arrows | Generated movement functional |
|---|---:|---:|---:|---:|---:|
| euler_3_churn_0 | 0.336 | 0.244 | 0.234 | 0.281 | 0.9148 |
| euler_3_churn_1 | 0.336 | 0.248 | 0.172 | 0.104 | 0.9252 |
| euler_8_churn_0 | 0.494 | 0.420 | 0.199 | 0.141 | 0.9062 |
| euler_8_churn_1 | 0.461 | 0.432 | 0.162 | 0.104 | 0.9050 |
| euler_32_churn_0 | 0.615 | 0.521 | 0.172 | 0.068 | 0.8980 |
| euler_32_churn_1 | 0.537 | 0.508 | 0.156 | 0.041 | 0.9002 |
| heun_32_churn_0 | 0.648 | 0.561 | 0.166 | 0.047 | 0.8962 |

Skeleton changes versus production, with paired episode-bootstrap 95% intervals:

- euler_3_churn_0: +0.0625 [+0.0032, +0.1334].
- euler_3_churn_1: +0.0000 [+0.0000, +0.0000].
- euler_8_churn_0: +0.0273 [-0.0187, +0.0749].
- euler_8_churn_1: -0.0098 [-0.0657, +0.0411].
- euler_32_churn_0: +0.0000 [-0.0468, +0.0483].
- euler_32_churn_1: -0.0156 [-0.0727, +0.0369].
- heun_32_churn_0: -0.0059 [-0.0665, +0.0539].

## p1f_random

Frozen reader real-cell kind accuracy 0.9983. Counts per real frame (reader / simulator): zombies 0.496 / 0.527, cows 0.496 / 0.523, skeletons 0.133 / 0.152, arrows 0.074 / 0.098. The high pooled accuracy includes mostly background; the per-kind count misses remain explicit.

Recorded movement functional 0.8619 [0.8322, 0.8890]. This is a linear projection in this model's token coordinates, NOT a probability or a calibrated physical movement reader.

| Sampler | Zombies | Cows | Skeletons | Arrows | Generated movement functional |
|---|---:|---:|---:|---:|---:|
| euler_3_churn_0 | 0.336 | 0.285 | 0.088 | 0.145 | 0.8644 |
| euler_3_churn_1 | 0.344 | 0.287 | 0.051 | 0.111 | 0.8652 |
| euler_8_churn_0 | 0.480 | 0.447 | 0.162 | 0.141 | 0.8583 |
| euler_8_churn_1 | 0.465 | 0.438 | 0.107 | 0.082 | 0.8580 |
| euler_32_churn_0 | 0.535 | 0.564 | 0.223 | 0.137 | 0.8491 |
| euler_32_churn_1 | 0.482 | 0.490 | 0.182 | 0.098 | 0.8492 |
| heun_32_churn_0 | 0.551 | 0.594 | 0.244 | 0.141 | 0.8467 |

P1-F's skeleton changes versus production, with paired episode-bootstrap 95% intervals:

- euler_3_churn_0: +0.0371 [+0.0203, +0.0547].
- euler_3_churn_1: +0.0000 [+0.0000, +0.0000].
- euler_8_churn_0: +0.1113 [+0.0743, +0.1491].
- euler_8_churn_1: +0.0566 [+0.0307, +0.0792].
- euler_32_churn_0: +0.1719 [+0.1266, +0.2192].
- euler_32_churn_1: +0.1309 [+0.0905, +0.1718].
- heun_32_churn_0: +0.1934 [+0.1440, +0.2410].

## What changes the causal reading

1. Step count matters even without changing integration order or removing churn. P1-F skeleton count is 0.051 with Euler-3/churn-1, 0.107 with Euler-8/churn-1 and 0.182 with Euler-32/churn-1. Removing churn also changes counts at fixed steps. Eight Euler steps without churn give 0.162; 32 without churn give 0.223 and Heun-32 gives 0.244, overshooting the reader's real 0.133 (simulator 0.152). These are count statistics, not proof of correct objects or trajectories.

2. More integration does not improve the movement projection on this panel. P1-F production is 0.8652 versus recorded 0.8619; Euler-32/churn-1 is 0.8492. Its change from production is -0.0160 [-0.0245, -0.0077]. Original production is 0.9252 versus recorded 0.9414. Therefore comparing only raw generated 0.925 versus 0.865 would misleadingly label a 0.060 physical regression: the real token projection also changes by about 0.080. This test does not reproduce a movement deficit after comparison with each model's own recorded reference. It also cannot certify physically correct movement: a single projection is incomplete.

3. The sampler result qualifies the statement that missing skeletons must be a defective learned distribution. It does NOT prove that the field is correct or rule out a loss-induced representation being harder for the production sampler. The TSP -> representation -> sampling-difficulty pathway remains open. Both loss and inference can contribute.

4. Earlier A changed step count, integration order and churn together. This factorial isolates the first two sampler settings separately within Euler. It remains a fixed-weight test, not a historical loss intervention. No recipe is selected by taking the best row.

## Instrument and source notes

The first smoke stopped at a parity check (max absolute difference 0.01092): the older solver helper uses a CPU schedule and a different arithmetic ordering. The retained failure log precedes the full run. Copying the native GPU schedule and Euler arithmetic gives max difference exactly zero for both panels and models. This is bf16 numerical-path sensitivity, not evidence of a mathematical error in the old algorithm. No full data were read before this correction.

[EDM's reference implementation](https://github.com/NVlabs/edm/blob/main/generate.py) exposes step count, churn and the Heun correction separately. This diagnostic extends the project's native arithmetic/precision rather than changing to all of NVIDIA's numerical conventions.

Raw per-sample arrays, checkpoint/reader hashes, plan/source hashes, parity checks and all intervals are in results.json. Reproduce with the project venv: python -m artifacts.experiments.20261031_grounding_loss_review.sampler_followup.run; then the same module path ending in analyze.
