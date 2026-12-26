# The pilot, measured against the earlier system

These are independent calculations from the saved observations and predictions. Intervals are central 95% resampling intervals over environments, preserving exchange pairs and quartets where relevant. They are conditional on one training per environment, on these data, and on the chosen tape of random looks. Each number is rounded after calculation. A step in these tables is a training update of 1,024 frames unless stated otherwise. Only completed outputs enter the tables.

## The place reader

The earlier agents are AP1.5 for Craftax and the preceding maze world. Matching updates 2,500 and 5,000 means 2.56 and 5.12 million frames respectively. Lower is better. Errors are in the judge's coarse picture units, multiplied by 1,000 for legibility. “With” is the new agent divided by the old. “Off” is the same ratio with both direct spatial reads withheld. “Interaction” divides With by Off. A value below 1 in this last column means that, in relative terms, the comparison favors the new agent more with this route available. The conditional one-step predictions and the part of the stack withheld matter for this interpretation.

### Craftax · 2,500 updates

| Cell cohort | Cells | Old | New | With | Off | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 308,745 | 0.4739 | 0.5719 | 1.207 [1.190, 1.224] | 1.197 [1.182, 1.213] | 1.008 [0.997, 1.020] |
| Returned within life | 25,541 | 1.0201 | 1.2855 | 1.260 [1.185, 1.342] | 0.994 [0.986, 1.002] | 1.267 [1.190, 1.351] |
| Same, gap ≥65 | 10,952 | 1.2576 | 1.4973 | 1.191 [1.079, 1.323] | 0.996 [0.983, 1.009] | 1.195 [1.077, 1.331] |
| Earlier life | 17,023 | 2.9299 | 2.9828 | 1.018 [0.918, 1.128] | 1.005 [0.994, 1.017] | 1.013 [0.918, 1.117] |
| Changed | 6,335 | 3.0542 | 3.7175 | 1.217 [1.127, 1.313] | 1.076 [1.063, 1.089] | 1.132 [1.049, 1.219] |
| Changed within life | 4,064 | 2.3347 | 3.0059 | 1.288 [1.168, 1.415] | 1.099 [1.083, 1.115] | 1.171 [1.063, 1.290] |
| Changed, earlier life | 2,271 | 4.3420 | 4.9909 | 1.149 [1.021, 1.297] | 1.038 [1.020, 1.057] | 1.107 [0.986, 1.246] |
| New evidence below 5% | 79 | 8.6973 | 12.8115 | 1.473 [1.223, 1.878] | 1.071 [1.014, 1.140] | 1.376 [1.124, 1.775] |
| Unobserved | 1,437 | 16.6356 | 16.6273 | 1.000 [0.964, 1.032] | 1.004 [0.971, 1.036] | 0.995 [0.974, 1.013] |

The pure-noise column isolates the pass starting without current appearance. The separate evaluator still gets actual lighting. “Cost of disabling” divides each agent’s error with retrieval off by its own error with retrieval on, across all noise levels. The floor uses each agent’s actual observation code.

| Cell cohort | Old cost of disabling | New cost of disabling | Pure-noise ratio | Ratio of floors | Worlds favoring new |
|---|---:|---:|---:|---:|---:|
| Recent | 1.16 [1.13, 1.20]× | 1.15 [1.12, 1.18]× | 1.237 [1.218, 1.257] | 0.994 [0.992, 0.997] | 3/144 |
| Returned within life | 19.58 [17.75, 21.55]× | 15.45 [14.15, 16.79]× | 1.482 [1.362, 1.625] | 0.988 [0.985, 0.991] | 15/144 |
| Same, gap ≥65 | 15.61 [13.34, 18.11]× | 13.06 [11.56, 14.72]× | 1.372 [1.209, 1.583] | 0.990 [0.984, 0.995] | 35/144 |
| Earlier life | 6.48 [5.39, 7.95]× | 6.40 [5.47, 7.66]× | 1.115 [0.987, 1.249] | 0.987 [0.983, 0.992] | 45/115 |
| Changed | 9.05 [8.19, 9.98]× | 8.00 [7.38, 8.69]× | 1.398 [1.269, 1.535] | 1.005 [1.001, 1.009] | 35/144 |
| Changed within life | 11.32 [10.04, 12.72]× | 9.66 [8.76, 10.65]× | 1.569 [1.388, 1.771] | 1.006 [1.000, 1.011] | 36/144 |
| Changed, earlier life | 6.87 [5.89, 8.08]× | 6.21 [5.46, 7.08]× | 1.299 [1.126, 1.493] | 1.004 [0.996, 1.011] | 46/115 |
| New evidence below 5% | 3.84 [2.45, 6.41]× | 2.79 [2.00, 4.12]× | 1.760 [1.369, 2.312] | 0.988 [0.973, 1.023] | 18/55 |
| Unobserved | 1.00 [0.96, 1.04]× | 1.00 [0.97, 1.04]× | 0.978 [0.948, 1.007] | 0.989 [0.978, 1.000] | 75/143 |

### Craftax · 5,000 updates

| Cell cohort | Cells | Old | New | With | Off | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 308,745 | 0.3789 | 0.3478 | 0.918 [0.908, 0.928] | 0.872 [0.860, 0.883] | 1.053 [1.041, 1.065] |
| Returned within life | 25,541 | 0.6263 | 0.5482 | 0.875 [0.832, 0.920] | 0.896 [0.882, 0.910] | 0.977 [0.926, 1.029] |
| Same, gap ≥65 | 10,952 | 0.7519 | 0.6403 | 0.852 [0.782, 0.924] | 0.889 [0.872, 0.905] | 0.958 [0.877, 1.043] |
| Earlier life | 17,023 | 2.3182 | 2.5096 | 1.083 [0.933, 1.230] | 0.919 [0.905, 0.932] | 1.178 [1.020, 1.336] |
| Changed | 6,335 | 1.8864 | 1.6821 | 0.892 [0.802, 0.988] | 1.059 [1.043, 1.074] | 0.842 [0.759, 0.933] |
| Changed within life | 4,064 | 1.4172 | 1.0727 | 0.757 [0.665, 0.860] | 1.064 [1.044, 1.083] | 0.712 [0.626, 0.808] |
| Changed, earlier life | 2,271 | 2.7260 | 2.7726 | 1.017 [0.873, 1.176] | 1.052 [1.028, 1.076] | 0.967 [0.830, 1.121] |
| New evidence below 5% | 79 | 6.3909 | 5.9092 | 0.925 [0.649, 1.281] | 1.101 [1.016, 1.182] | 0.840 [0.602, 1.153] |
| Unobserved | 1,437 | 15.8112 | 14.2789 | 0.903 [0.842, 0.965] | 0.970 [0.922, 1.016] | 0.931 [0.893, 0.969] |

The pure-noise column isolates the pass starting without current appearance. The separate evaluator still gets actual lighting. “Cost of disabling” divides each agent’s error with retrieval off by its own error with retrieval on, across all noise levels. The floor uses each agent’s actual observation code.

| Cell cohort | Old cost of disabling | New cost of disabling | Pure-noise ratio | Ratio of floors | Worlds favoring new |
|---|---:|---:|---:|---:|---:|
| Recent | 1.29 [1.25, 1.32]× | 1.22 [1.19, 1.26]× | 0.883 [0.871, 0.896] | 1.019 [1.017, 1.021] | 132/144 |
| Returned within life | 30.09 [27.53, 32.79]× | 30.81 [28.30, 33.41]× | 0.846 [0.790, 0.903] | 1.021 [1.018, 1.025] | 109/144 |
| Same, gap ≥65 | 24.40 [21.37, 27.86]× | 25.48 [22.71, 28.47]× | 0.813 [0.730, 0.906] | 1.023 [1.017, 1.028] | 87/144 |
| Earlier life | 8.15 [6.79, 10.07]× | 6.92 [5.61, 8.91]× | 1.099 [0.982, 1.208] | 1.016 [1.011, 1.021] | 51/115 |
| Changed | 13.39 [11.93, 15.15]× | 15.90 [13.87, 18.32]× | 1.018 [0.910, 1.129] | 1.019 [1.014, 1.023] | 89/144 |
| Changed within life | 16.88 [14.52, 19.62]× | 23.72 [20.63, 27.20]× | 0.786 [0.669, 0.925] | 1.020 [1.014, 1.025] | 98/144 |
| Changed, earlier life | 10.15 [8.60, 12.17]× | 10.49 [8.66, 12.94]× | 1.134 [0.989, 1.283] | 1.017 [1.009, 1.025] | 60/115 |
| New evidence below 5% | 4.60 [2.63, 9.02]× | 5.47 [3.00, 11.22]× | 1.055 [0.712, 1.539] | 1.033 [0.997, 1.050] | 33/55 |
| Unobserved | 0.94 [0.89, 1.00]× | 1.01 [0.96, 1.07]× | 0.879 [0.815, 0.944] | 1.012 [1.001, 1.024] | 101/143 |

### Maze · 2,500 updates

| Cell cohort | Cells | Old | New | With | Off | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 218,275 | 2.9225 | 3.2045 | 1.097 [1.088, 1.105] | 1.089 [1.081, 1.097] | 1.007 [1.002, 1.011] |
| Long return | 8,165 | 11.7729 | 12.2110 | 1.037 [1.015, 1.059] | 1.034 [1.021, 1.046] | 1.004 [0.981, 1.027] |
| Other angle | 3,184 | 11.6352 | 12.0924 | 1.039 [1.005, 1.073] | 1.035 [1.017, 1.053] | 1.004 [0.971, 1.037] |
| Both return groups | 11,349 | 11.7343 | 12.1777 | 1.038 [1.019, 1.057] | 1.034 [1.023, 1.045] | 1.004 [0.985, 1.023] |
| Small | 5,933 | 11.4635 | 11.7442 | 1.024 [0.996, 1.052] | 1.045 [1.030, 1.060] | 0.980 [0.955, 1.007] |
| Large | 5,416 | 12.0309 | 12.6527 | 1.052 [1.028, 1.075] | 1.021 [1.006, 1.036] | 1.030 [1.004, 1.056] |
| Unobserved | 721 | 19.8406 | 21.7784 | 1.098 [1.026, 1.169] | 1.075 [1.037, 1.117] | 1.021 [0.971, 1.072] |

The pure-noise column isolates the pass starting without current appearance. The separate evaluator still gets actual lighting. “Cost of disabling” divides each agent’s error with retrieval off by its own error with retrieval on, across all noise levels. The floor uses each agent’s actual observation code.

| Cell cohort | Old cost of disabling | New cost of disabling | Pure-noise ratio | Ratio of floors | Worlds favoring new |
|---|---:|---:|---:|---:|---:|
| Recent | 1.05 [1.04, 1.05]× | 1.04 [1.03, 1.05]× | 1.112 [1.098, 1.126] | 0.957 [0.955, 0.959] | 0/96 |
| Long return | 1.86 [1.78, 1.93]× | 1.85 [1.77, 1.93]× | 1.063 [1.033, 1.094] | 0.964 [0.956, 0.972] | 33/96 |
| Other angle | 1.52 [1.43, 1.61]× | 1.51 [1.41, 1.62]× | 1.065 [1.021, 1.110] | 0.961 [0.946, 0.974] | 42/96 |
| Both return groups | 1.76 [1.70, 1.82]× | 1.75 [1.68, 1.82]× | 1.064 [1.039, 1.088] | 0.963 [0.956, 0.970] | 31/96 |
| Small | 1.85 [1.77, 1.93]× | 1.88 [1.79, 1.98]× | 1.049 [1.014, 1.085] | 0.967 [0.958, 0.976] | 17/48 |
| Large | 1.67 [1.58, 1.76]× | 1.62 [1.54, 1.71]× | 1.078 [1.046, 1.112] | 0.960 [0.948, 0.969] | 14/48 |
| Unobserved | 1.08 [0.98, 1.19]× | 1.06 [0.97, 1.16]× | 1.073 [1.001, 1.152] | 0.977 [0.955, 1.000] | 35/74 |

### Maze · 5,000 updates

| Cell cohort | Cells | Old | New | With | Off | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| Recent | 218,275 | 2.1516 | 1.8698 | 0.869 [0.862, 0.876] | 0.881 [0.873, 0.889] | 0.986 [0.981, 0.992] |
| Long return | 8,165 | 7.9459 | 7.1220 | 0.896 [0.869, 0.921] | 0.980 [0.967, 0.993] | 0.914 [0.886, 0.941] |
| Other angle | 3,184 | 8.5801 | 7.8456 | 0.914 [0.876, 0.952] | 0.957 [0.934, 0.980] | 0.955 [0.918, 0.991] |
| Both return groups | 11,349 | 8.1238 | 7.3250 | 0.902 [0.880, 0.921] | 0.975 [0.963, 0.986] | 0.925 [0.902, 0.946] |
| Small | 5,933 | 7.7415 | 6.9311 | 0.895 [0.859, 0.926] | 0.980 [0.964, 0.998] | 0.913 [0.876, 0.946] |
| Large | 5,416 | 8.5427 | 7.7565 | 0.908 [0.884, 0.931] | 0.968 [0.954, 0.982] | 0.938 [0.911, 0.963] |
| Unobserved | 721 | 16.6197 | 16.7607 | 1.008 [0.922, 1.097] | 0.993 [0.934, 1.045] | 1.016 [0.949, 1.083] |

The pure-noise column isolates the pass starting without current appearance. The separate evaluator still gets actual lighting. “Cost of disabling” divides each agent’s error with retrieval off by its own error with retrieval on, across all noise levels. The floor uses each agent’s actual observation code.

| Cell cohort | Old cost of disabling | New cost of disabling | Pure-noise ratio | Ratio of floors | Worlds favoring new |
|---|---:|---:|---:|---:|---:|
| Recent | 1.09 [1.08, 1.10]× | 1.11 [1.09, 1.12]× | 0.873 [0.862, 0.885] | 0.957 [0.955, 0.959] | 96/96 |
| Long return | 2.49 [2.37, 2.61]× | 2.72 [2.57, 2.88]× | 0.884 [0.842, 0.921] | 0.962 [0.954, 0.969] | 79/96 |
| Other angle | 1.80 [1.65, 1.98]× | 1.89 [1.72, 2.08]× | 0.909 [0.854, 0.961] | 0.956 [0.945, 0.967] | 69/96 |
| Both return groups | 2.28 [2.17, 2.40]× | 2.47 [2.32, 2.61]× | 0.892 [0.859, 0.921] | 0.961 [0.954, 0.967] | 87/96 |
| Small | 2.46 [2.34, 2.59]× | 2.69 [2.52, 2.89]× | 0.867 [0.813, 0.913] | 0.968 [0.961, 0.975] | 44/48 |
| Large | 2.11 [1.94, 2.28]× | 2.25 [2.06, 2.44]× | 0.915 [0.880, 0.947] | 0.952 [0.941, 0.961] | 43/48 |
| Unobserved | 1.17 [1.03, 1.31]× | 1.15 [1.01, 1.29]× | 1.051 [0.943, 1.165] | 0.958 [0.938, 0.976] | 41/74 |

### First view after death

These are unchanged places last seen in an earlier life. The illumination split at 0.5 was suggested by checkpoint 2. The first checkpoint is an earlier point on the same training trajectory. Ratios below 1 favor the new system.

| Condition | Updates | Cells | With | Off | Pure noise | Floor |
|---|---:|---:|---:|---:|---:|---:|
| Reset | 2500 | 3239 | 0.973 [0.840, 1.129] | 0.967 [0.939, 0.992] | 1.110 [0.959, 1.267] | 0.982 [0.962, 1.001] |
| Reset, bright | 2500 | 1656 | 1.410 [1.290, 1.540] | 1.032 [1.008, 1.054] | 1.478 [1.358, 1.616] | 0.963 [0.833, 1.098] |
| Reset, dark | 2500 | 1583 | 0.682 [0.591, 0.785] | 0.868 [0.849, 0.889] | 0.745 [0.638, 0.864] | 0.985 [0.977, 0.996] |
| Later in life | 2500 | 13784 | 1.115 [1.042, 1.197] | 1.019 [1.007, 1.031] | 1.145 [1.042, 1.277] | 0.988 [0.984, 0.993] |
| Reset | 5000 | 3239 | 1.105 [0.922, 1.294] | 0.961 [0.940, 0.983] | 1.110 [0.986, 1.229] | 1.006 [0.991, 1.019] |
| Reset, bright | 5000 | 1656 | 1.539 [1.416, 1.677] | 1.008 [0.978, 1.038] | 1.352 [1.268, 1.455] | 0.948 [0.858, 1.054] |
| Reset, dark | 5000 | 1583 | 0.590 [0.496, 0.689] | 0.917 [0.898, 0.940] | 0.723 [0.616, 0.829] | 1.014 [1.008, 1.021] |
| Later in life | 5000 | 13784 | 1.001 [0.867, 1.148] | 0.902 [0.885, 0.918] | 0.978 [0.830, 1.148] | 1.018 [1.013, 1.023] |

## The belief and next reward in Craftax

Scores use real observations, commands, health, survival and rewards from the replay, with the predictor queried **before** the outcome. The targets are the next reward bins. Figures here are **thousandths of a nat** per transition. The first two columns are losses. Every change column is positive for a benefit of the new or intact version. “Foreign” replaces Mamba's direct past with a different world's. “Empty” removes it. In the first block of each world there is no such direct historical input for the new reader.

### Original judge, recomputed

| When | Updates | Steps | Old | New | Old minus new | New, foreign cost | New, empty cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| First 64 | 2500 | 9,210 | 208.79 | 204.80 | 3.99 [-0.13, 7.83] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Late | 2500 | 181,224 | 212.26 | 211.15 | 1.11 [-0.07, 2.38] | 0.38 [0.15, 0.66] | 1.23 [0.83, 1.68] |
| Late, awake | 2500 | 145,935 | 211.01 | 208.97 | 2.04 [0.76, 3.38] | 0.13 [0.02, 0.26] | 1.68 [1.22, 2.17] |
| Late, asleep | 2500 | 35,289 | 217.42 | 220.15 | -2.73 [-5.70, -0.06] | 1.43 [0.40, 2.64] | -0.62 [-1.85, 0.58] |
| First paid waking | 2500 | 738 | 3415.82 | 3263.36 | 152.46 [87.56, 217.29] | 101.25 [76.55, 129.88] | 314.73 [262.92, 372.75] |
| Later waking | 2500 | 1,252 | 1970.82 | 1955.93 | 14.89 [-6.52, 38.52] | 0.51 [-2.25, 3.43] | 9.25 [6.51, 12.19] |
| First 64 | 5000 | 9,210 | 171.74 | 166.04 | 5.70 [2.34, 9.28] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Late | 5000 | 181,224 | 173.93 | 170.94 | 2.99 [1.84, 4.15] | 2.00 [0.99, 3.22] | 2.31 [1.17, 3.76] |
| Late, awake | 5000 | 145,935 | 173.68 | 169.70 | 3.98 [2.94, 5.01] | 0.20 [0.06, 0.34] | 0.31 [-0.01, 0.62] |
| Late, asleep | 5000 | 35,289 | 174.98 | 176.08 | -1.10 [-4.39, 2.25] | 9.43 [4.24, 15.68] | 10.62 [4.83, 17.86] |
| First paid waking | 5000 | 738 | 2072.50 | 2143.41 | -70.91 [-145.63, 2.98] | 514.34 [412.48, 627.97] | -100.23 [-161.60, -37.87] |
| Later waking | 5000 | 1,252 | 1545.75 | 1517.75 | 28.01 [-0.76, 57.07] | 10.36 [2.16, 19.76] | 23.81 [11.29, 37.31] |

### Same interventions in both agents

The original scorer reads the older agent only with its real past. This extends the same interventions to that checkpoint using the [independent CPU reference](REPLAY.md). “Life” suppresses direct access to earlier lives while preserving the current life. “Additional cost” subtracts the older agent’s cost from the new agent’s, paired by recipient and donor. Late means from observation 1,265. Transitions after deaths carry the actual inserted reset indices.

| When and how | Updates | Old cost | New cost | Additional cost |
|---|---:|---:|---:|---:|
| Late · Foreign | 2500 | -0.00 [-0.00, 0.00] | 0.38 [0.16, 0.64] | 0.38 [0.16, 0.64] |
| Late · Empty | 2500 | 0.36 [0.10, 0.60] | 1.22 [0.81, 1.66] | 0.86 [0.52, 1.24] |
| Late · Life | 2500 | 0.43 [0.26, 0.60] | 1.27 [0.88, 1.69] | 0.84 [0.56, 1.16] |
| Late, awake · Foreign | 2500 | -0.00 [-0.00, 0.00] | 0.13 [0.02, 0.25] | 0.13 [0.02, 0.25] |
| Late, awake · Empty | 2500 | 0.72 [0.47, 0.97] | 1.69 [1.23, 2.18] | 0.98 [0.63, 1.35] |
| Late, awake · Life | 2500 | 0.54 [0.32, 0.75] | 1.15 [0.78, 1.54] | 0.61 [0.40, 0.86] |
| Late, asleep · Foreign | 2500 | 0.00 [-0.00, 0.00] | 1.44 [0.42, 2.62] | 1.43 [0.42, 2.62] |
| Late, asleep · Empty | 2500 | -1.14 [-2.15, -0.16] | -0.73 [-1.97, 0.47] | 0.41 [-0.46, 1.28] |
| Late, asleep · Life | 2500 | -0.02 [-0.05, 0.02] | 1.75 [0.75, 3.02] | 1.77 [0.78, 3.03] |
| Late · Foreign | 5000 | 0.05 [-0.04, 0.15] | 1.99 [0.97, 3.21] | 1.94 [0.95, 3.12] |
| Late · Empty | 5000 | 0.92 [0.07, 1.89] | 2.36 [1.21, 3.82] | 1.44 [0.67, 2.32] |
| Late · Life | 5000 | 0.31 [-0.08, 0.74] | 2.54 [1.24, 4.17] | 2.23 [1.20, 3.52] |
| Late, awake · Foreign | 5000 | -0.02 [-0.08, 0.05] | 0.18 [0.04, 0.31] | 0.19 [0.05, 0.33] |
| Late, awake · Empty | 5000 | -0.20 [-0.79, 0.38] | 0.31 [-0.00, 0.61] | 0.50 [0.05, 0.96] |
| Late, awake · Life | 5000 | -0.31 [-0.56, -0.08] | 0.30 [0.19, 0.42] | 0.61 [0.38, 0.86] |
| Late, asleep · Foreign | 5000 | 0.32 [-0.09, 0.78] | 9.47 [4.24, 15.80] | 9.15 [4.12, 15.26] |
| Late, asleep · Empty | 5000 | 5.55 [2.09, 9.81] | 10.86 [5.00, 18.25] | 5.31 [2.07, 9.26] |
| Late, asleep · Life | 5000 | 2.87 [1.17, 4.96] | 11.80 [5.33, 20.01] | 8.93 [4.01, 15.27] |

Mean deviation of CPU from native on the same late subset, in the same units. For denials the discrepancy is between intervention effects. The correlation is for the unedited reward log probabilities on the whole panel.

| Agent | Updates | Own | Foreign | Empty | Correlation |
|---|---:|---:|---:|---:|---:|
| old | 2500 | -0.129 | — | — | 0.999975 |
| new | 2500 | -0.056 | -0.001 | -0.013 | 0.999980 |
| old | 5000 | 0.152 | — | — | 0.999899 |
| new | 5000 | 0.038 | -0.015 | 0.047 | 0.999879 |

### Is there evidence about a particular mechanic?

Still in thousandths of a nat. Both histories are borrowed. Each recipient gets one donor matching the named law and another with a different value. Each donor serves in both conditions. Positive means the donor with the right law helped more. Event-specific splits are exploratory and must be read alongside all steps. Attacks were inferred independently from the recorded creature and cooldown transitions. See [protocol](HARM.md).

| Law and cohort | Updates | Steps | Quartets | Old benefit | New benefit |
|---|---:|---:|---:|---:|---:|
| Recovery period, all late | 2500 | 145976 | 29 | -0.00 [-0.00, 0.00] | 0.06 [-0.07, 0.20] |
| Recovery period, regained health | 2500 | 2438 | 29 | 0.01 [-0.03, 0.06] | -0.15 [-1.40, 1.09] |
| Zombie damage, all late | 2500 | 151001 | 30 | 0.00 [-0.00, 0.00] | 0.06 [-0.10, 0.21] |
| Zombie damage, awake attack | 2500 | 1243 | 30 | 0.03 [-0.01, 0.06] | -0.66 [-2.41, 1.18] |
| Zombie damage, other injury | 2500 | 964 | 30 | 0.00 [-0.04, 0.04] | 3.01 [0.42, 5.53] |
| Zombie damage, cleaner hits | 2500 | 1043 | 30 | 0.02 [-0.02, 0.05] | -0.97 [-2.87, 0.87] |
| Recovery period, all late | 5000 | 145976 | 29 | -0.03 [-0.17, 0.09] | 0.56 [-0.14, 1.44] |
| Recovery period, regained health | 5000 | 2438 | 29 | -3.34 [-8.51, 1.21] | 0.98 [-5.70, 8.68] |
| Zombie damage, all late | 5000 | 151001 | 30 | -0.01 [-0.14, 0.11] | -0.40 [-1.16, 0.24] |
| Zombie damage, awake attack | 5000 | 1243 | 30 | 1.82 [-3.50, 7.11] | 19.64 [8.75, 31.33] |
| Zombie damage, other injury | 5000 | 964 | 30 | -1.55 [-3.32, 0.08] | -1.11 [-7.14, 5.20] |
| Zombie damage, cleaner hits | 5000 | 1043 | 30 | 1.78 [-4.42, 7.76] | 21.75 [9.80, 34.28] |

## Does the motor use what it asks for?

Each score is the percentage of commands matching a scripted or trained teacher from a recorded state. Changes are percentage points. Positive means the original motor did better. Interventions alter the motor's direct memory only. The full belief and world remain. The history comparison can measure a requirement of the teacher, which is distinct from needing that history to earn reward. The first eight decisions of each window are excluded.

### Craftax · 2,500 updates

| Cohort | Decisions | Intact % | Foreign cost | Empty cost | 64 only cost | Target filter cost |
|---|---:|---:|---:|---:|---:|---:|
| All awake | 7,214 | 54.27 | 3.83 [2.94, 4.76] | 7.96 [6.93, 8.93] | 0.50 [0.01, 0.99] | — |
| History-sensitive | 1,452 | 32.71 | 2.07 [0.13, 4.13] | 5.79 [3.72, 7.82] | 0.34 [-0.69, 1.41] | — |
| Others | 5,762 | 59.70 | 4.27 [3.27, 5.29] | 8.50 [7.35, 9.63] | 0.54 [0.05, 1.03] | — |
| Change command | 1,151 | 22.68 | 2.09 [-0.14, 4.43] | 3.74 [1.84, 5.79] | 0.09 [-0.93, 1.13] | — |
| Change direction | 249 | 4.82 | -0.40 [-1.84, 0.91] | -1.20 [-3.61, 1.03] | 0.80 [0.00, 2.10] | — |
| Interact | 227 | 75.33 | 4.85 [-0.46, 10.97] | -1.76 [-7.58, 4.02] | 0.44 [-2.89, 4.07] | — |
| Build | 407 | 12.04 | 5.65 [2.71, 9.09] | 11.06 [8.09, 14.08] | -0.74 [-3.11, 1.52] | — |

### Craftax · 5,000 updates

| Cohort | Decisions | Intact % | Foreign cost | Empty cost | 64 only cost | Target filter cost |
|---|---:|---:|---:|---:|---:|---:|
| All awake | 7,214 | 58.36 | 4.23 [3.48, 5.05] | 5.21 [4.28, 6.20] | -0.07 [-0.53, 0.39] | — |
| History-sensitive | 1,452 | 34.85 | 3.58 [1.68, 5.69] | 2.82 [0.87, 5.02] | 0.28 [-0.73, 1.30] | — |
| Others | 5,762 | 64.28 | 4.39 [3.64, 5.21] | 5.81 [4.85, 6.85] | -0.16 [-0.64, 0.32] | — |
| Change command | 1,151 | 25.02 | 4.00 [2.52, 5.66] | 0.96 [-0.70, 2.73] | -0.17 [-1.29, 1.00] | — |
| Change direction | 249 | 8.43 | 0.80 [-1.72, 3.29] | -6.83 [-10.53, -2.99] | -1.20 [-3.65, 1.15] | — |
| Interact | 227 | 70.93 | 4.41 [-1.47, 10.15] | -7.49 [-11.96, -3.03] | 0.44 [-2.36, 3.41] | — |
| Build | 407 | 15.23 | 5.90 [0.99, 12.06] | 8.11 [3.95, 13.51] | -0.49 [-1.98, 0.82] | — |

### Maze · 2,500 updates

| Cohort | Decisions | Intact % | Foreign cost | Empty cost | 64 only cost | Target filter cost |
|---|---:|---:|---:|---:|---:|---:|
| Original exam | 7,800 | 42.53 | 0.68 [-0.69, 2.02] | 2.74 [0.65, 4.88] | 2.87 [1.59, 4.04] | -4.74 [-6.59, -2.69] |
| Corrected exam | 9,591 | 41.35 | 0.96 [-0.42, 2.31] | 5.24 [2.77, 7.55] | 2.37 [0.93, 3.62] | -3.03 [-4.75, -1.24] |
| All valid | 21,429 | 47.15 | 0.94 [-0.02, 1.84] | 4.23 [2.27, 6.19] | 1.48 [0.44, 2.50] | -1.98 [-3.46, -0.46] |
| Known, sensitive | 7,309 | 44.21 | 1.76 [0.46, 3.10] | 8.36 [6.20, 10.46] | 4.41 [3.16, 5.54] | -2.45 [-4.37, -0.46] |
| Search, sensitive | 2,282 | 32.21 | -1.62 [-4.62, 1.10] | -4.73 [-6.72, -2.26] | -4.16 [-6.16, -2.30] | -4.91 [-6.82, -2.54] |
| Target alone | 6,192 | 45.75 | 2.05 [0.56, 3.61] | 9.48 [7.22, 11.63] | 4.91 [3.51, 6.22] | -3.05 [-5.55, -0.65] |
| Layout alone | 433 | 35.10 | -3.46 [-7.00, 0.00] | -1.62 [-7.27, 4.40] | -2.31 [-8.59, 4.73] | -1.85 [-7.60, 4.50] |
| Both | 684 | 35.96 | 2.49 [-0.30, 4.80] | 4.53 [0.76, 7.97] | 4.09 [0.00, 7.53] | 2.63 [-1.59, 6.31] |
| Hidden ≥65 | 10,980 | 49.08 | 1.85 [0.63, 3.02] | 8.17 [6.48, 9.89] | 4.25 [3.20, 5.31] | -1.71 [-3.27, -0.01] |
| Same, no payment | 9,476 | 49.10 | 1.88 [0.73, 3.03] | 7.89 [6.19, 9.66] | 4.22 [2.97, 5.57] | -1.00 [-2.54, 0.57] |
| Same, earlier payment | 1,504 | 48.94 | 1.66 [-2.92, 4.19] | 9.91 [4.09, 14.12] | 4.45 [2.02, 7.15] | -6.18 [-12.66, -1.17] |
| Shown | 495 | 67.68 | 9.29 [4.97, 12.96] | -5.25 [-9.59, -0.66] | -0.61 [-3.16, 2.20] | -8.48 [-12.29, -4.40] |
| New instruction | 37 | 54.05 | 13.51 [4.35, 24.32] | 13.51 [-7.14, 33.33] | 10.81 [0.00, 22.22] | -5.41 [-20.45, 9.09] |

The earlier and corrected teachers disagree on 3,615 jointly valid decisions. The two definitions of history sensitivity admit 7,800 and 9,591, with 5,488 in common. See [teacher check](MAZE.md).

### Maze · 5,000 updates

| Cohort | Decisions | Intact % | Foreign cost | Empty cost | 64 only cost | Target filter cost |
|---|---:|---:|---:|---:|---:|---:|
| Original exam | 7,800 | 44.58 | 2.38 [0.57, 4.26] | 3.73 [1.32, 6.27] | 4.58 [2.96, 6.07] | -3.78 [-6.15, -1.10] |
| Corrected exam | 9,591 | 44.30 | 1.94 [-0.26, 4.09] | 7.60 [4.80, 10.40] | 4.85 [2.79, 6.78] | -0.83 [-3.36, 1.79] |
| All valid | 21,429 | 48.37 | 1.39 [-0.21, 3.02] | 4.48 [2.41, 6.53] | 2.25 [0.62, 3.85] | -1.97 [-3.62, -0.30] |
| Known, sensitive | 7,309 | 47.85 | 3.28 [0.92, 5.93] | 11.33 [8.66, 14.07] | 7.92 [5.94, 9.69] | 0.21 [-2.71, 3.28] |
| Search, sensitive | 2,282 | 32.95 | -2.37 [-5.45, 0.61] | -4.34 [-7.29, -1.16] | -5.00 [-6.89, -2.82] | -4.16 [-7.14, -0.92] |
| Target alone | 6,192 | 49.63 | 3.38 [0.84, 6.29] | 12.40 [9.65, 15.19] | 8.43 [6.09, 10.50] | -0.92 [-4.44, 2.61] |
| Layout alone | 433 | 40.65 | 2.77 [-2.45, 8.05] | 3.93 [-1.78, 10.91] | 6.00 [-1.47, 14.65] | 7.16 [0.00, 16.12] |
| Both | 684 | 36.26 | 2.78 [-1.95, 8.16] | 6.29 [1.49, 12.11] | 4.53 [0.97, 8.18] | 5.99 [1.15, 10.63] |
| Hidden ≥65 | 10,980 | 51.24 | 2.47 [0.55, 4.68] | 9.41 [7.14, 11.84] | 6.72 [4.71, 8.64] | -0.45 [-3.09, 2.38] |
| Same, no payment | 9,476 | 50.39 | 0.81 [-0.67, 2.36] | 8.24 [5.95, 10.68] | 5.75 [3.99, 7.52] | -0.72 [-3.19, 2.15] |
| Same, earlier payment | 1,504 | 56.58 | 12.90 [7.40, 19.44] | 16.76 [11.48, 21.06] | 12.83 [7.57, 18.16] | 1.26 [-4.90, 4.83] |
| Shown | 495 | 82.83 | 14.14 [9.54, 18.56] | -4.04 [-8.28, -0.41] | -2.63 [-6.46, 1.10] | -3.23 [-7.00, 0.22] |
| New instruction | 37 | 54.05 | 10.81 [0.00, 22.22] | 2.70 [-25.81, 29.04] | -5.41 [-22.58, 8.33] | -8.11 [-28.12, 8.11] |

The earlier and corrected teachers disagree on 3,615 jointly valid decisions. The two definitions of history sensitivity admit 7,800 and 9,591, with 5,488 in common. See [teacher check](MAZE.md).

### Controlled hidden goals

Same evidence up to the choice, two different instructions for previously noticed objects absent at pixel level for at least 65 steps, two incompatible teacher commands. “Both” requires getting both commands right on the same history. “Assignment” compares the mean of the two correct-label accuracies to the mean after interchanging their labels. It is zero for an agent that gives the same answer to both instructions. The paired unit is a maze.

The instantaneous switch uses 12 enriched mazes. The sustained assignments are a subset for which both instructions can be held legally and still result in the very same recorded rewards up to that decision. The historical motor is a positive control on that test. These results come from CPU replays. See [current cue](CUE_TEST.md), [sustained cue](CONSISTENT.md), and [historical comparison](OLDER_MOTOR.md).

| Test | Updates | Pairs | Switched % | Both % | Assignment benefit |
|---|---:|---:|---:|---:|---:|
| One decision | 2500 | 905 | 4.20 [1.70, 7.43] | 0.88 [0.00, 1.78] | 0.44 [-0.84, 1.85] |
| Sustained | 2500 | 386 | 6.22 [3.66, 9.13] | 1.30 [0.00, 2.50] | -0.39 [-1.55, 1.16] |
| One decision | 5000 | 905 | 12.49 [7.12, 18.40] | 3.76 [1.62, 6.05] | 2.76 [0.39, 5.13] |
| Sustained | 5000 | 386 | 16.06 [11.05, 23.00] | 4.40 [1.85, 7.67] | 1.42 [-4.17, 7.59] |
| Historical, sustained | 3,000 motor | 386 | 64.77 [50.14, 77.92] | 40.67 [29.02, 53.87] | 49.22 [34.81, 62.96] |

## Do the losses interfere?

Each entry is the estimated fraction of a receiving module's own progress undone by another module's gradients on the common projections, in percent. Negative estimates favor the recipient. These are products across different microbatches, with an adaptive scale. The interval resamples blocks of approximately 200 updates. Where estimates of self-progress can cross zero the ratio is unstable. Intervals in this table use only positive denominator draws and report the share omitted. The direct pilot scorer uses all draws.

| Recipient | By world | By belief | By motor | Draws excluded % |
|---|---:|---:|---:|---:|
| craftax · world | — | -0.01 [-0.47, 0.42] | -5.78 [-14.45, 1.73] | 0.00 |
| craftax · belief | -0.00 [-0.13, 0.16] | — | -6.93 [-30.20, 20.45] | 0.00 |
| craftax · motor | -0.02 [-0.07, 0.01] | -0.11 [-0.63, 0.20] | — | 0.00 |
| maze · world | — | -0.24 [-0.46, -0.03] | -5.83 [-25.54, 8.53] | 0.00 |
| maze · belief | -0.12 [-0.24, -0.01] | — | 177.74 [-326.00, 764.32] | 0.00 |
| maze · motor | -0.00 [-0.05, 0.01] | 0.18 [-0.48, 2.20] | — | 18.22 |

Product magnitudes can differ substantially. A negative diagonal on an individual field is possible because this is a cross-microbatch estimate. This diagnostic is distinct from a run with private projections. See [the research note](RESEARCH.md#7-additional-checks-on-the-interpretation).
