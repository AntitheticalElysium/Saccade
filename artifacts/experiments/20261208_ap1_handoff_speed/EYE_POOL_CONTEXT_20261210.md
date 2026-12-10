# Look-token pooling during sparse eye training, 10 December

The look head pools a scene token over its input windows. Online teaching currently passes only its four sampled descriptors to the head. Bootstrap and serving pass all 49. The final MLP combines each local descriptor with the pooled token through a GELU, so changing that token can change the relative window scores. A common additive shift would cancel under both the fitting loss and the policy softmax.

## Frozen head

I kept the weights, factual history, periphery, noise, teacher and four alternatives identical. I changed only the windows available to the scene token. Both probabilities were renormalized over the same four at temperature 0.125, using 64 independently sampled four-window subsets per site. Rank reversal counts the six unordered pairs per set. DEV has 160 factual states from 120 distinct held-out episodes of the identical frozen Craftax world, with 40 states apiece at ordinary play, changed reward, terminal and near-terminal times. The teacher records all 49 joint log probabilities there. Intervals resample whole parent episodes and preserve all repeated subsets within each site. This panel deliberately gives rare outcomes considerable weight.

| Pure learned head | Mean probability mass reassigned | Four-way modal choice changed | Pairs reversed | Joint log score, four-context minus full-context | Full-context over uniform within the same four |
|---|---:|---:|---:|---:|---:|
| Update 5,000, version 1213 | 6.63% [5.88, 7.43] | 9.09% [7.90, 10.32] | 5.01% | −0.00067 [−0.00328, +0.00100] nats | +0.01548 [0.00238, 0.03257] |
| Fixed-80 study, version 354 | 4.79% [4.30, 5.28] | 7.07% [6.25, 7.87] | 4.00% | +0.00044 [−0.00057, +0.00139] nats | +0.00924 [0.00164, 0.01887] |

The upper tail is larger. Median / 90th / 99th percentile mass reassigned were 3.4 / 16.0 / 49.8% for the late eye. On its own 608 dense TRAIN bootstrap sites, scoring the four choices in a four-window context reduced the average measured joint and visual credits by 0.00455 and 0.00688 teacher standard deviations. The full-context advantage over uniform in the same four was 0.09985 and 0.14532 standard deviations, respectively. Those estimates reuse fitted anchors and should not be generalized as held-out effects.

## Matched sparse-learning test

Three runs used freshly initialized heads, different packet splits of the 608 dense TRAIN sites, and the same 160 untouched DEV states. Each started with 700 dense bootstrap updates and normalization fitted only on 288 sites. The two arms then took identical optimizer states, four labels per sparse site, minibatches, four head updates per 16 fresh sites, and 1:1 dense bootstrap replay. Both were evaluated by running all 49 windows. The sole change was pooling four versus 49 windows while fitting the four fresh labels. There were 192 online-training and 128 held-out TRAIN sites in each split. The first reading used 48 updates on one pass through the online packets; the second used 192 with new random alternatives on later passes. The bootstrap split was by entire stored packets; no individual bootstrap episode identifiers were saved.

| Seed | DEV deployed joint log score, full-context training minus four, 48 updates | Same, 192 updates | Held-out visual credit difference, 192 updates, teacher SD |
|---|---:|---:|---:|
| 917729 | −0.00043 [−0.00266,+0.00226] | +0.00008 [−0.00150,+0.00169] | +0.01500 |
| 918121 | −0.00036 [−0.00285,+0.00154] | +0.00018 [−0.00253,+0.00276] | −0.02276 |
| 318219 | −0.00004 [−0.00092,+0.00078] | −0.00096 [−0.00303,+0.00101] | −0.00006 |

All six DEV joint intervals include zero. Full-policy TV between the matched refits after 192 updates was 4.5–8.7%, despite their tiny average teacher differences. Held-out visual differences had mixed signs. These are paired one-step, fixed-world, factually acquired histories. They cannot identify a contribution to a naturally acquired multi-step tail. Matching the pooling context would take no additional physical or counterfactual *world* passes, since physical features for all 49 are computed already. Retaining half-precision descriptors for a complete current 16-site packet would cost an extra 0.70 MiB at width 512 plus the sampled indices. Exact fitting would compute head activations on 49 windows before gathering the four scored alternatives.

[CPU test](eye_pool_context.py) · [Machine-readable paired results](run/eye_pool_context_20261210.json) · [Independent panel collection](../20261207_eye_outcome_credit/collect.py) · [Head implementation](../20261207_ap1p4_joint_look/look.py)
