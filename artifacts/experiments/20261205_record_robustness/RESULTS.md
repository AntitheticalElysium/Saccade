# The newest spatial-record contribution in Pac-Man

The fixed Craftax record has held-out causal clock evidence. The P1.5 two-way input swap transfers most of the due-versus-delayed timing through the record. S2 also preserves the energy, food and drink timing on generated histories under its reported starting strata. The tests below concern the denoiser's record in the fixed-camera Pac-Man checkpoint. They leave the path through Mamba and the factual warm state alone. [P1.5 clock swap](../20261116_p15/RESULTS.md) · [S2 clock rollouts](../20261119_s2/RESULTS.md)

## Causal duration of the error

Exploit the record's linear update to correct a particular age band of writes. Each intervention adds the difference between the true and sampled contribution of a selected write after multiplying by its exact S4 pole for its age. All emitted frames and action histories are generated under their respective branches. The denoiser consumes the intervened record only on the next prediction. Real observations are oracle evidence for the diagnostics.

| Write errors corrected at every denoiser read | Original 40 starts | 96 FINAL starts |
|---|---:|---:|
| None | 30.0% | 31.25% |
| All generated writes | 90.0% | — |
| Single newest write | — | **81.25%** |
| Newest three | **90.0%** | **81.25%** |
| Older only | 30.0% for ages 3–5 or 6–9 | 27.08% for ages 3–9 |

At 60 game updates, correcting the newest write yields +50.0 points [38.5, 60.4] on FINAL. Older writes remain unchanged, and as the correction improves the sampled frames it can also change what is later written at older ages. The result identifies the short path that initiates feedback amplification. It does not measure an age-independent effect of corrupting the record later on a different trajectory.

On the original panel, correcting only modes 0–7, 8–15 or 16–31 yields 55.0%, 77.5% and 82.5%. Corresponding intervals versus native are [+12.5, +40.0], [+32.5, +62.5] and [+37.5, +67.5] points. The bands carry partly overlapping corrective information. Replacing dream write tails older than four or eight steps with the last observed coarse view preserves the result at exactly 30%. [Causal panel](run/causal.json) · [FINAL replication](run/final.json)

## Two deployable interventions failed

1. Learn a local additive correction from pairs of one-step sampled coarse observations and actual observations under the same factual prefix. Apply it only to the three newest generated writes on the denoiser path. The clean matched CNN keeps the native result of 37.5%. The trained correction drops to 31.25%, −6.25 points [−12.5, −1.56] on 64 reserved DEV starts. Emitter, Mamba and all older record contributions continue as before. [Learned write](run/recent.json)
2. Replace only the newest write with a copy of the previous observation, giving the denoiser unchanged older S4 history and the separate native temporal window. Applying that rule to the original checkpoint yields 3.1% versus its native 35.9%. A 240-step adaptation of the denoiser using matched real future targets yields 6.3%, while the matched clean continuation gets 20.3%. This is a short continuation with a frozen perception and fixed old warm caches. Motivation for jointly learning to use multiple context routes remains, and the measured one-frame-lag intervention fails. [Lagged newest write](run/latest_lag.json)

No record mechanism or canonical setting has been adopted from these experiments.
