# Complete sampler endpoints

All 30 declared cells; four independent futures per prefix, first 200 dev episodes. Brier is fair Monte Carlo-corrected. Achievement columns are outcome-selected recall diagnostics, not unconditional event probabilities. Original P1 is a descriptive reference, not a matched causal arm. Paired episode intervals for every field are in paired_analysis.json.

## p1f, random gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0431 | 0.0196 | 0.0111 | 0.1421 | 0.6551 | 0.7833 | 0.3235 | 0.1981 | 0.5022 |
| e3c0 | 0.0600 | 0.0263 | 0.0233 | 0.1354 | 0.6272 | 0.7947 | 0.3535 | 0.1876 | 0.4550 |
| e8c1 | 0.0609 | 0.0242 | 0.0469 | 0.1282 | 0.6217 | 0.7511 | 0.2752 | 0.1314 | 0.3877 |
| e8c0 | 0.0658 | 0.0269 | 0.0518 | 0.1256 | 0.6066 | 0.7557 | 0.2910 | 0.1694 | 0.3608 |
| e32c1 | 0.0633 | 0.0291 | 0.0566 | 0.1218 | 0.6172 | 0.7612 | 0.2495 | 0.1369 | 0.3688 |

## p1f, guided gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0466 | 0.0162 | 0.0715 | 0.1255 | 0.9506 | 0.7706 | 0.4001 | 0.3279 | 0.5461 |
| e3c0 | 0.0627 | 0.0229 | 0.0974 | 0.1164 | 0.9364 | 0.7770 | 0.4585 | 0.2927 | 0.4954 |
| e8c1 | 0.0632 | 0.0213 | 0.1289 | 0.1068 | 0.9481 | 0.7347 | 0.3677 | 0.2127 | 0.4077 |
| e8c0 | 0.0666 | 0.0247 | 0.1327 | 0.1178 | 0.9319 | 0.7400 | 0.3686 | 0.2546 | 0.3911 |
| e32c1 | 0.0670 | 0.0230 | 0.1416 | 0.1107 | 0.9474 | 0.7396 | 0.3601 | 0.1888 | 0.3745 |

## beta, random gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0374 | 0.0205 | 0.0059 | 0.1374 | 0.1591 | 0.4517 | 0.3024 | 0.1986 | 0.4202 |
| e3c0 | 0.0520 | 0.0294 | 0.0250 | 0.1285 | 0.1490 | 0.5916 | 0.3457 | 0.1491 | 0.3777 |
| e8c1 | 0.0549 | 0.0256 | 0.0420 | 0.1204 | 0.1836 | 0.5155 | 0.3282 | 0.1329 | 0.3183 |
| e8c0 | 0.0566 | 0.0276 | 0.0576 | 0.1185 | 0.1983 | 0.5595 | 0.3232 | 0.1609 | 0.2991 |
| e32c1 | 0.0598 | 0.0294 | 0.0644 | 0.1159 | 0.2042 | 0.5346 | 0.3246 | 0.1532 | 0.3044 |

## beta, guided gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0421 | 0.0152 | 0.0506 | 0.1242 | 0.9637 | 0.4506 | 0.2226 | 0.2191 | 0.4349 |
| e3c0 | 0.0566 | 0.0228 | 0.0719 | 0.1118 | 0.9559 | 0.5833 | 0.2539 | 0.1647 | 0.3942 |
| e8c1 | 0.0600 | 0.0209 | 0.0898 | 0.1008 | 0.9639 | 0.5096 | 0.2554 | 0.1281 | 0.3258 |
| e8c0 | 0.0578 | 0.0207 | 0.0973 | 0.1106 | 0.9574 | 0.5518 | 0.2401 | 0.1563 | 0.3007 |
| e32c1 | 0.0598 | 0.0245 | 0.1177 | 0.1172 | 0.9565 | 0.5320 | 0.2590 | 0.1595 | 0.3173 |

## original, random gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0454 | 0.0211 | 0.0000 | 0.1445 | 0.8632 | 0.6875 | 0.1245 | 0.1331 | 0.2282 |
| e3c0 | 0.0534 | 0.0246 | 0.0010 | 0.1445 | 0.8719 | 0.7542 | 0.1236 | 0.1294 | 0.2135 |
| e8c1 | 0.0564 | 0.0216 | 0.0078 | 0.1387 | 0.8950 | 0.7563 | 0.1724 | 0.1650 | 0.2237 |
| e8c0 | 0.0618 | 0.0253 | 0.0105 | 0.1388 | 0.8916 | 0.7549 | 0.1606 | 0.1739 | 0.2229 |
| e32c1 | 0.0620 | 0.0262 | 0.0146 | 0.1348 | 0.9036 | 0.7675 | 0.1703 | 0.1788 | 0.2276 |

## original, guided gaze

| Algorithm | Random positive reward | Random reward Brier | Risky death | Risky death Brier | Table reward | Wake reward | Zombie reward | Cow reward | Skeleton reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3c1 | 0.0452 | 0.0206 | 0.0000 | 0.1445 | 0.8533 | 0.6873 | 0.1668 | 0.1488 | 0.2341 |
| e3c0 | 0.0527 | 0.0234 | 0.0010 | 0.1445 | 0.8622 | 0.7536 | 0.1629 | 0.1434 | 0.2203 |
| e8c1 | 0.0559 | 0.0211 | 0.0078 | 0.1387 | 0.8915 | 0.7574 | 0.2044 | 0.1787 | 0.2320 |
| e8c0 | 0.0613 | 0.0242 | 0.0096 | 0.1407 | 0.8851 | 0.7532 | 0.1885 | 0.1836 | 0.2268 |
| e32c1 | 0.0621 | 0.0253 | 0.0136 | 0.1348 | 0.9025 | 0.7682 | 0.2023 | 0.1888 | 0.2351 |

`eNcC`: N Euler steps, churn C, fixed sigma_max=5. Production is e3c1. The higher-terminal-noise test is separate in initialization/. No timing claims: runtime includes sharing and pauses.
