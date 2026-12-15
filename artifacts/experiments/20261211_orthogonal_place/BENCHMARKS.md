# Detailed comparisons

Pixel and common latent percentages are ratios of sums at two matched noise levels, weighted 0.10 and 0.55. Negative values mean less error. Intervals resample whole episodes together. Lower predicted error than the same world with an empty bank shows the value of usable evidence on that panel.

## Selected high-load monitor episodes

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 341 | -23.23% [-40.27, -10.83] | -14.17% [-27.87, -6.31] | -29.83% [-59.68, +38.38] |
| orthogonal | 94673 | 341 | -17.55% [-40.65, +0.25] | -6.33% [-26.30, +7.28] | -26.09% [-58.26, +40.66] |
| mub_min | 73034 | 341 | -27.49% [-41.79, -15.17] | -18.88% [-30.18, -3.80] | -34.04% [-59.81, +19.38] |
| mub_min | 94673 | 341 | -16.90% [-38.43, -1.16] | -6.55% [-23.29, +7.12] | -28.11% [-57.97, +29.41] |
| balanced_min | 73034 | 341 | -17.45% [-39.49, -1.70] | -5.60% [-24.52, +6.63] | -26.19% [-59.50, +48.32] |
| balanced_min | 94673 | 341 | -12.95% [-38.64, +9.30] | +1.32% [-24.26, +23.24] | -24.30% [-60.33, +51.53] |

## Independent high-load DEV cohort

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 390 | -3.15% [-5.55, +0.00] | -1.50% [-4.00, +0.65] | -61.54% [-73.91, -46.68] |
| orthogonal | 94673 | 390 | -3.54% [-10.91, +0.72] | -2.15% [-7.28, +1.26] | -62.97% [-76.67, -45.36] |
| mub_min | 73034 | 390 | -4.00% [-10.16, +0.06] | -2.32% [-6.61, +0.60] | -60.95% [-74.00, -44.76] |
| mub_min | 94673 | 390 | -3.93% [-14.25, +2.17] | -3.07% [-12.25, +2.65] | -62.22% [-76.76, -43.42] |
| balanced_min | 73034 | 390 | -0.85% [-8.84, +5.64] | +1.37% [-6.21, +9.29] | -60.07% [-73.97, -42.92] |
| balanced_min | 94673 | 390 | -2.56% [-10.21, +2.25] | -2.84% [-9.94, +1.33] | -61.56% [-75.65, -42.84] |

## Ordinary DEV revisits

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 1036 | -0.53% [-1.84, +0.72] | -0.64% [-2.38, +1.22] | -58.14% [-67.44, -47.50] |
| orthogonal | 94673 | 1036 | -1.05% [-3.28, +0.98] | -1.34% [-3.95, +1.50] | -57.09% [-66.10, -46.96] |
| mub_min | 73034 | 1036 | +1.18% [-0.61, +3.00] | +1.87% [-0.63, +4.76] | -58.09% [-67.06, -47.87] |
| mub_min | 94673 | 1036 | -1.13% [-2.75, +0.67] | -1.81% [-3.54, +0.00] | -56.61% [-65.57, -46.52] |
| balanced_min | 73034 | 1036 | +1.51% [-0.54, +3.72] | +2.68% [+0.13, +5.48] | -57.11% [-65.89, -47.18] |
| balanced_min | 94673 | 1036 | -0.65% [-1.96, +0.66] | -0.77% [-2.33, +0.91] | -56.75% [-65.52, -46.86] |

## Previously witnessed terrain changes on DEV

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 4083 | -3.08% [-4.55, -1.49] | -2.00% [-3.15, -0.83] | -24.31% [-29.46, -19.03] |
| orthogonal | 94673 | 4083 | +2.38% [+0.48, +4.09] | +3.22% [+1.99, +4.48] | -28.01% [-32.69, -22.52] |
| mub_min | 73034 | 4083 | -0.05% [-2.42, +2.62] | -0.10% [-1.95, +2.05] | -24.43% [-29.33, -18.98] |
| mub_min | 94673 | 4083 | +2.48% [+0.41, +4.50] | +1.64% [-0.07, +3.47] | -26.98% [-32.13, -21.48] |
| balanced_min | 73034 | 4083 | -3.04% [-4.76, -1.26] | -1.68% [-2.98, -0.35] | -25.62% [-30.83, -20.07] |
| balanced_min | 94673 | 4083 | -0.12% [-1.50, +1.23] | +0.96% [-0.17, +2.11] | -28.05% [-32.85, -22.65] |

## Missing motion on high-load monitor episodes

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 341 | +27.32% [+14.47, +46.97] | +26.69% [+13.92, +46.38] | +139.71% [+67.27, +248.97] |
| orthogonal | 94673 | 341 | +29.42% [+12.24, +52.85] | +31.05% [+16.20, +52.43] | +142.41% [+64.77, +254.06] |
| mub_min | 73034 | 341 | +18.06% [-0.88, +39.33] | +18.44% [+2.58, +39.00] | +121.10% [+44.00, +239.71] |
| mub_min | 94673 | 341 | +25.14% [+9.67, +46.58] | +26.35% [+11.37, +47.72] | +125.55% [+53.80, +237.89] |
| balanced_min | 73034 | 341 | +19.48% [+5.05, +40.72] | +21.73% [+8.59, +42.37] | +119.98% [+51.16, +225.58] |
| balanced_min | 94673 | 341 | +26.62% [+9.15, +48.48] | +27.53% [+12.38, +48.53] | +129.54% [+54.67, +243.19] |

## All map cells on the high-load panel

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 16128 | -4.26% [-6.51, -2.25] | -3.94% [-5.50, -2.79] | -8.11% [-14.06, -0.71] |
| orthogonal | 94673 | 16128 | -1.67% [-3.48, -0.07] | -0.83% [-2.39, +0.59] | -7.51% [-13.00, -0.91] |
| mub_min | 73034 | 16128 | -4.08% [-6.40, -2.03] | -3.91% [-6.30, -1.61] | -8.64% [-13.96, -2.50] |
| mub_min | 94673 | 16128 | -4.64% [-6.86, -2.84] | -4.34% [-5.91, -3.03] | -8.35% [-13.84, -2.13] |
| balanced_min | 73034 | 16128 | -2.96% [-5.08, -1.17] | +0.59% [-1.16, +2.19] | -7.82% [-13.89, +0.16] |
| balanced_min | 94673 | 16128 | -0.27% [-3.19, +2.69] | +0.93% [-1.46, +3.63] | -7.43% [-13.47, +0.26] |

## All map cells on ordinary episodes

| Writer | Seed | Scored cells | Pixel error vs ridge | Common latent error vs ridge | Pixel error vs own empty |
| --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | 48384 | -0.80% [-1.15, -0.43] | -1.83% [-2.14, -1.51] | -9.60% [-11.67, -7.60] |
| orthogonal | 94673 | 48384 | +0.55% [+0.01, +1.09] | -0.53% [-1.04, +0.02] | -8.63% [-10.56, -6.74] |
| mub_min | 73034 | 48384 | -1.04% [-1.50, -0.53] | -1.99% [-2.46, -1.50] | -9.36% [-11.35, -7.41] |
| mub_min | 94673 | 48384 | -0.61% [-1.23, +0.23] | -1.63% [-2.27, -0.76] | -8.80% [-10.71, -6.91] |
| balanced_min | 73034 | 48384 | -0.66% [-1.16, -0.12] | +1.15% [+0.70, +1.61] | -9.14% [-11.06, -7.25] |
| balanced_min | 94673 | 48384 | +1.03% [+0.54, +1.64] | +0.78% [+0.25, +1.45] | -8.66% [-10.50, -6.86] |

## Geometry, allocation and reader crossovers

| Comparison on the high-load monitor | Archived pixel error |
| --- | --- |
| mub_min vs mub_0_replicate | -21.51% [-33.15, -7.14] |
| mub_min vs balanced_min_0_replicate | +0.78% [-5.94, +9.59] |
| mub_min vs orthogonal_0_replicate | +1.62% [-5.60, +14.40] |
| mub_task vs mub_min_0_replicate | +2.23% [-2.57, +5.83] |
| balanced_task vs balanced_min_0_replicate | +1.76% [-1.90, +4.68] |
| mub_ridge vs flipped_ridge_0_replicate | -4.39% [-11.78, +3.95] |
| mub_ridge vs balanced_ridge_0_replicate | +8.61% [+0.14, +20.84] |
| mub_ridge vs learned_ridge_0_replicate | -1.34% [-15.40, +15.16] |
| mub_min vs orthogonal_73034_replicate | -5.56% [-13.12, +7.25] |
| mub_min vs balanced_min_73034_replicate | -12.17% [-21.48, +2.81] |
| orthogonal-on-ridge vs ridge_73034_replicate | -18.69% [-37.61, -5.50] |
| orthogonal vs ridge-on-orthogonal_73034_replicate | -20.23% [-39.60, -5.74] |
| mub_min vs orthogonal_94673_replicate | +0.78% [-6.48, +15.82] |
| mub_min vs balanced_min_94673_replicate | -4.53% [-15.13, +15.20] |
| orthogonal-on-ridge vs ridge_94673_replicate | -17.84% [-35.92, -5.45] |
| orthogonal vs ridge-on-orthogonal_94673_replicate | -14.69% [-35.79, -2.13] |

## Matched AP1 continuation costs

| Writer | Seed | Observed frames | Seconds at 64 | Seconds at 256 | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| ridge | 73034 | 163840 | 2.269 | 8.788 | 3.609 |
| ridge | 94673 | 163840 | 2.306 | 8.937 | 3.603 |
| orthogonal | 73034 | 163840 | 2.146 | 8.201 | 3.599 |
| orthogonal | 94673 | 163840 | 2.131 | 8.073 | 3.578 |
| mub_min | 73034 | 163840 | 2.268 | 8.441 | 3.494 |
| mub_min | 94673 | 163840 | 2.251 | 8.442 | 3.467 |
| balanced_min | 73034 | 163840 | 2.279 | 8.419 | 3.494 |
| balanced_min | 94673 | 163840 | 2.263 | 8.521 | 3.467 |

## Self-fed 32-step visual prediction

| Writer and seed | Control | Pixels, steps 1–8 | Pixels, steps 17–32 | Pixels, all 32 | Latents, all 32 | Paths with premature terminal, candidate/ridge |
| --- | --- | --- | --- | --- | --- | --- |
| mub_min_73034 | fixed | -31.48% [-63.56, +5.48] | +12.07% [-0.41, +33.27] | +9.94% [-3.63, +27.39] | +1.41% [-10.34, +15.12] |  |
| mub_min_73034 | own | -26.12% [-58.27, +8.00] | +1.43% [-14.81, +23.72] | +3.45% [-9.66, +19.91] | -3.08% [-14.22, +8.89] | 4/8 |
| mub_min_94673 | fixed | -24.93% [-54.23, +9.68] | -15.71% [-50.61, +33.42] | -14.13% [-42.54, +28.24] | -11.03% [-30.80, +12.49] |  |
| mub_min_94673 | own | -25.42% [-54.23, +8.41] | -17.35% [-52.31, +22.26] | -15.46% [-43.24, +20.12] | -11.42% [-31.30, +10.06] | 11/9 |
| orthogonal_73034 | fixed | -2.51% [-7.25, +4.97] | +24.17% [-5.48, +54.16] | +20.08% [-4.48, +43.57] | +11.70% [-9.81, +37.61] |  |
| orthogonal_73034 | own | +5.08% [-4.45, +13.13] | +9.41% [-8.75, +24.47] | +10.83% [-5.89, +28.51] | +4.86% [-12.02, +24.85] | 10/8 |
| orthogonal_94673 | fixed | -16.90% [-34.44, +7.81] | -10.96% [-23.32, +3.97] | -11.86% [-25.07, +5.26] | -14.61% [-25.83, -0.94] |  |
| orthogonal_94673 | own | -20.68% [-35.68, -0.43] | -14.85% [-22.43, -6.31] | -17.14% [-23.89, -10.14] | -18.00% [-24.98, -10.71] | 5/9 |

## Factual downstream heads on scored minibatches

| Writer | Seed | Panel | Observed minibatches | tsp | rec | reward_forecast_1 | cont_forecast |
| --- | --- | --- | --- | --- | --- | --- | --- |
| orthogonal | 73034 | ordinary | 48 | -3.35% | -1.94% | -1.74% | +0.52% |
| orthogonal | 73034 | replicate | 16 | -4.74% | -3.67% | +3.20% | +28.27% |
| orthogonal | 94673 | ordinary | 48 | -0.59% | +0.65% | -5.00% | +8.86% |
| orthogonal | 94673 | replicate | 16 | -1.52% | +1.10% | +0.59% | +1.27% |
| mub_min | 73034 | ordinary | 48 | -4.36% | -2.86% | -0.91% | -7.78% |
| mub_min | 73034 | replicate | 16 | -6.04% | -4.64% | -0.63% | -29.74% |
| mub_min | 94673 | ordinary | 48 | -1.14% | -0.10% | +3.97% | -2.44% |
| mub_min | 94673 | replicate | 16 | -2.06% | -0.22% | +11.22% | -5.98% |
| balanced_min | 73034 | ordinary | 48 | -4.50% | -2.27% | -3.40% | -36.70% |
| balanced_min | 73034 | replicate | 16 | -5.97% | -3.50% | -1.99% | -50.33% |
| balanced_min | 94673 | ordinary | 48 | +5.49% | +1.05% | +0.25% | +25.10% |
| balanced_min | 94673 | replicate | 16 | +6.44% | +1.59% | +7.46% | +18.52% |

Dreams use recorded motion and commands in both conditions. Fixed uses matched fixation and actual outcome inputs. Own samples fixation, reward and continuation. A terminal signal is fed back while all 32 visual steps continue for comparability. Factual head results weight each scored minibatch equally and are descriptive.
