# Does Mamba need an explicit clock?

Age lets a reader prefer new or old evidence even at exactly the same content similarity. The Phase 5 coefficient was +0.00366086. With equal content match this favors the older of two entries 5,000 and 5 observations old by a factor of 1.02561. It is a weak tilt toward **older** evidence. Both recurrent state and the last four observations already convey temporal information by different mechanisms.

## Matched prediction experiment

We fixed the trained joint endpoint, including the spatial pathway and the forecast heads. We recorded the actual lower state at each percept and command and trained relative time scores through Mamba layers 4–6 and the original reward and conditional continuation likelihood. The reference log scores had zero maximum error after preserving the projection shapes, including the exact length of the final block. Earlier unpaired shape choices caused pointwise differences up to .0625. Those scores were discarded.

Each learned arm started neutral. The scalar refit has one free coefficient. Fields and rotations have 128 learned query coefficients each. Both use the same eight content-query channels. Fields are 16 overlapping log-Gaussians whose widths in linear time grow with delay. The phase comparison has eight paired relative frequencies, mathematically a rotated query against a fixed time key. It preserves positive content weights. It is not the existing camera RoPE transplanted into Mamba. [Protocol](TIME.md) · [Fitting code](age.py) · [Scores](time_scores.json).

| Improvement over the original, millionths of a nat per observation | 24 paired roots | 48 further roots, 95% paired interval |
|---|---:|---:|
| Remove explicit age | +0.54 | +11.37 [−7.29, +28.76] |
| Refit log slope | −4.32 | +11.26 [−2.44, +24.84] |
| Overlapping time fields | +33.93 | +31.96 [+8.01, +55.92] |
| Relative phases | +9.40 | +17.60 [+3.20, +32.30] |

The gain from fields over phases was 14.36 [−6.29, 34.11] on the 48-map panel. Fields over the refitted scalar gave 20.70 [−4.74, 44.37] overall. Beyond 768 steps the latter contrast is 36.89 [8.05, 63.71]. These are small effects. A 32-millionth reduction in a 0.1435 loss is about 0.022%. We had set a material threshold of 500 millionths. No timing comparison met it. The panels were familiar from Phase 5, and the marginal intervals do not account for exploratory comparisons.

We also gave each basis an artificial question that explicitly demands time. On 6,000 trials per task, choosing the closest of 12 sampled lags for one of eight requested intervals gave 99.92% for fields, 97.02% for phases and 9.95% for the scalar. For an oscillation at a represented frequency, added afterwards as a positive control, phases scored 96.03%, fields 41.87%. At an off-grid period of 128 steps, phases scored 29.17% and fields 41.35%. These are basis capacity tests, never training labels for the agent. [Controls](temporal_geometry.json).

## Consequence

Keep dates. Start the belief reader without an explicit age term. Preserve its pre-command state and learned addresses. With zero explicit age, the sufficient statistic is an 8 × 256 sum of outer products of the previous command key and subsequent state value. Use the five-step queue and flush on body reset. Separate short-term state and factual records still have to be stored. [The implementation](table.py) matches direct reads with a maximum message error of 2.68e−7 and relative gradient norm error of 1.73e−7 in [the algebra test](table_parity.json). That identity applies to zero-age access only. A learned kernel over arbitrary age generally cannot be replaced by that sum.

Keep the denoiser's order and nonlinear clock. Holding log age at a constant while retaining order and camera match increased frozen changed-cell error by 8.46% [5.04%, 12.85%]. Its overall periphery effect was +0.54%. Those are training-corruption errors, not accuracy points. It is a different job from inferring body dynamics.

[What this has to do with the brain](RESEARCH.md) · [Current design and limitations](RESULTS.md)

At normal deployment corruption on the adapted writer, holding the visual age input constant cost 2.69 points of changed-place accuracy [1.61, 3.86]. The benefit in that consumer is strong enough to retain its nonlinear clock. The memory study's [independent affinity census](../20261221_memory_readings/recency_kernel.json) found that without Mamba’s explicit age, 81.10% of its mass was on older lives compared with 80.96% under uniform access. This is compatible with a weak overall recency preference. Aggregate age histograms are not a test of whether specific queries condition on particular evidence.
