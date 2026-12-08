# Predictive eye depth and causal reuse

The frozen reference is the future-fine-plus-reward eye on the past-glimpse checkpoint. All six readouts use 673 TRAIN, 251 validation and 495 DEV requests from the archived teacher tape. They regress both scene-centered teacher scores with the same optimizer, validation checkpoint selection, temperature and uniform floor. The paired inputs have the original actions, context noise and real sharp acquisitions. The new block-1 features equal the earlier feature tape bit for bit. Nothing in the main world is retrained to fit the students.

| Eye readout | Validation MSE | Same uniform draw | Same modal window | Total variation |
|---|---:|---:|---:|---:|
| Block 1 | 0.004748 | 42.02% | 52.93% | 0.1747 |
| Blocks 1–2 | 0.003452 | 45.01% | 56.77% | 0.1550 |
| Blocks 1–3 | 0.002549 | 48.73% | 63.84% | 0.1392 |
| Blocks 1–4, native four-frame history | 0.002129 | 50.19% | 64.85% | 0.1266 |
| Blocks 1–4, current frame at block 4 | 0.002164 | 49.88% | 64.04% | 0.1284 |
| Blocks 1–2, cached previous field and sharp crop | 0.003579 | 45.40% | 55.96% | 0.1576 |

Same-draw agreement integrates the overlap of the inverse-CDF intervals with the same uniform random variate. These are matched-state scores before either policy changes what it sees. The two block-4 readouts have a modal agreement of 92.3% with each other and a total variation of 0.0289. On the original fixed-history requests, the block-4 historical route's paired change compared with current-only is −0.0000005 [−0.0000314, +0.0000304] in future fine log score and −0.000057 [−0.000484, +0.000408] in reward log score (episode bootstrap). Current-only still reads the predictive belief and the periphery record. It bypasses the denoiser's direct previous-frame attention for gaze.

The learned block-2 cross-attention stress test writes one compact field of keys/values from the previous observation, then lets every current gaze candidate query the whole field. It achieved 45.43% draw agreement and 58.38% modal agreement, versus block 2's 45.01% and 56.77%. Swapping the field with one from another episode dropped same-draw agreement to 38.72% and raised teacher-score MSE from 0.00332 to 0.00638. The reader used previous observations, with little net gain over the unaugmented two-block read. It did not advance to GPU timing or its own-history replay.

## Execution checks

44 DEV smoke requests verify that changing the unseen current crop leaves all four pre-look taps unchanged. The shape-preserving writer at the first temporal block is bit-equal to the native bank on those requests. The compact writer reuses the existing physical K/V and computes only the acquired fine updates through blocks 1–3 before projecting their block-4 K/V. Physical rows match exactly. Fine K/V move slightly with the reduced bf16 GEMM shapes. The initial compact tolerance check exposed that difference. Compact and shape-preserving paths are priced separately.

The cache-free prefill batches current noisy coarse and lighting embeddings, the record projection and the action-conditioned block modulations over the chunk. The gaze scan still reads live belief, samples a look, encodes the actual crop, and updates Mamba at each step. The compact read omits current fine rows because physical attention cannot access them. This changes the physical GEMM shapes, so its decision parity is measured separately.

This uses the separation between a reusable write/prefill and a read from [DeepSeek-V4.1-Flash §§2.2–2.3](https://arxiv.org/html/2609.19969v1#S2.SS2) and [YOCO §2](https://arxiv.org/html/2405.05254v2). The present 49-window prediction stays dense, and no sparse index was introduced. The local memory analogue is the earlier [four-store T3 run](../20261202_t3_shared_stores/RESULTS.md), which kept eight read sites.

## Matched 64-step training timing

Each arm used the same seven 16-stream training tapes, optimizer and full losses. The means use updates 2–7. The two chooser runs averaged 2.527 and 2.499 seconds per update. Percentages use the faster chooser.

| Arm | Seconds per update | Overhead | Selector and preparation |
|---|---:|---:|---:|
| Block 1 | 2.699 | 8.0% | 0.291 s |
| Blocks 1–2 | 2.723 | 9.0% | 0.330 s |
| Blocks 1–2 plus previous representation | 2.757 | 10.3% | 0.361 s |
| Blocks 1–3 | 2.795 | 11.8% | 0.382 s |
| Blocks 1–4, current-only | 2.833 | 13.4% | 0.418 s |
| Blocks 1–4, current-only, batched prefill | 2.837 | 13.5% | 0.393 s |
| Blocks 1–4, history, compact writer | 2.949 | 18.0% | 0.539 s |
| Blocks 1–4, history, shape-preserving writer | 3.074 | 23.0% | 0.664 s |

The batched prefill cut selector work by 25 ms per 64-step update at depth 4. Its end-to-end timing was within 4 ms of native current-only. In the four matched parity chunks it changed 107 of 4,096 sampled looks, with mean policy TV 0.00232. The compact temporal writer changed 20 of 4,096 looks compared with its shape-preserving writer, with mean TV 0.00057. All matched timing and parity runs include real crops and live Mamba updates. These are 64-step P1.5 measurements with the ordinary full denoiser training loss. AP1 with place memory and the 256-step schedule were outside this benchmark.

## Longer head training

The 3,400-update fit used the same initial seed, teachers, features, rate, and minibatch sequence. The validation scores at 850 reproduced the short fits. Selection used held-out validation in both runs. The trained heads use the original runtime shape.

| Eye | Validation MSE, 850 → 3,400 | Same draw | Same mode | TV |
|---|---:|---:|---:|---:|
| Block 1 | 0.00475 → 0.00356 | 42.02% → 42.51% | 52.93% → 58.18% | 0.1747 → 0.1598 |
| Blocks 1–3 | 0.00255 → 0.00183 | 48.73% → 50.41% | 63.84% → 69.09% | 0.1392 → 0.1246 |
| Blocks 1–4, current-only | 0.00216 → 0.00150 | 49.88% → 53.30% | 64.04% → 71.52% | 0.1284 → 0.1090 |

Readout learning accounts for some of the gap. The long block-1 fit remains below the short block-3 fit. The validation curves still improve at 3,400, so these fits do not identify a ceiling. The previous three-arm 128-update adaptation trained the world and left the gaze scorer fixed. Neither that run nor this frozen-feature fit measures representation reorganization under a joint shallow-eye objective.

## Independent own-history replay

64 natural 128-step episodes and 64 event-enriched 40-step clips. Arms share recorded motor actions, warm history, gaze draws, and noise for independent future probes. The selected sharp observation and the predicted belief thereafter belong to each arm. Hostile eligibility is common across arms, based on the former chooser's previous capture followed by movement out of that fixation. The score is the eye's probability mass on windows covering the moved target. Intervals resample episodes. The eight-arm replay uses batches of five episodes, so absolute values belong to this campaign's uniforms and opportunity tape.

| Eye readout | Natural hostile reacquisition | Event hostile reacquisition | Natural fine log-score change vs full |
|---|---:|---:|---:|
| Full | 58.02% | 40.93% | 0 |
| Block 1 | 52.97% | 38.43% | −0.000346 |
| Blocks 1–2 | 54.71% | 40.77% | −0.000499 |
| Blocks 1–3 | 57.11% | 41.32% | −0.000358 |
| Blocks 1–4, current-only | 57.82% | 40.89% | −0.000230 |
| Blocks 1–4, with history | 57.78% | 40.96% | −0.000096 |
| Blocks 1–2 plus previous representation | 53.54% | 39.66% | −0.000286 |

Natural support is 111 hostile opportunities in 39 episodes. The current-only block-4 arm gains +4.85 points [3.30, 6.44] over block 1 and differs from the full eye by −0.20 [−1.80, +1.26] points. On the 58 event-panel hostile opportunities its change against full is −0.04 [−2.13, +2.47] points. Its natural water-following change is −1.24 [−2.26, −0.13] points and its event water change is +1.65 [+0.22, +3.19] on fewer opportunities. Natural future fine log score against full is −0.000230 [−0.000923, +0.000448] nats per RGB scalar. The ordinary next-reward log score and the negative anchor score likewise have paired intervals spanning zero. The archive contains the raw policy, acquisitions and same-state expert distributions for every arm.

A further CPU control fit blocks 3 and 4 directly to the measured two-component prediction credit, with the same 673 requests and independent validation of the policy temperature. Both chose the 400-step snapshot. Later fitting raised the held-out credit-regression error. Against longer distillation, the direct block-4 arm gave −0.000132 [−0.000566, +0.000322] natural future fine log score but +0.0213 [+0.0019, +0.0420] reward log score at selected negative requests. This one-step fixed-history control does not establish better recurrent behavior.

## Deeper cache-free frontier and original head

| Eye | Same uniform draw | Same modal window | TV | Seconds per update | Above faster chooser |
|---|---:|---:|---:|---:|---:|
| Blocks 1–5, fresh readout | 51.02% | 67.07% | 0.1222 | 2.810 | 12.4% |
| Blocks 1–6, fresh readout | 55.36% | 73.33% | 0.1024 | 2.898 | 16.0% |
| Blocks 1–7, fresh readout | 58.87% | 78.59% | 0.0844 | 2.888 | 15.6% |
| Blocks 1–8, fresh readout | 72.84% | 86.26% | 0.04184 | 2.949 | 18.0% |
| **Blocks 1–8, original trained head** | **85.78%** | **96.97%** | **0.01354** | **2.941** | **17.7%** |

The original head holds its exact normalization and weights. Removing the two direct past-frame attention reads leaves within-frame attention at both temporal layers and the original 8-layer computation. The current eye still receives action, belief and periphery-record inputs. On the teacher's own held-out tape, deleting the direct past attention while leaving current inputs and retained state fixed reduces future fine log score by 0.000008 [−0.000025, +0.000010]. The deployed optimization batches the current observation and action-only projections before the recurrent scan, shares spatial rotary sine/cosine across blocks, and uses phase zero for single-frame temporal attention. In 4,096 matched live looks with 10 resets, this optimized execution changed 90 sampled windows compared with the same native current-only computation in its full token layout. Mean TV was 0.00192. The paired replay uses the optimized eye computation with live actual observations. Its input-only projections are batched per replay step rather than over the whole clip.

On the two own-history replays, the original eight-block head's agreement with the full eye **evaluated on its same acquired state** was 85.78% for natural and 84.94% for event clips. Interval endpoints below are paired episode-bootstrap intervals.

| Contrast vs full eye | Natural | Event |
|---|---:|---:|
| Original current-only head, hostile reacquisition, points | −0.24 [−0.43, −0.04] | −0.24 [−0.49, −0.04] |
| Original current-only head, water following, points | −0.13 [−0.31, +0.05] | +0.14 [−0.20, +0.49] |
| Original current-only head, future fine log score | −0.00033 [−0.00087, +0.00023] | −0.00031 [−0.00099, +0.00035] |
| Longer-fit current-only block-4 head, hostile, points | +0.11 [−1.17, +1.31] | −0.76 [−2.00, +0.87] |
| Longer-fit current-only block-4 head, water, points | −1.33 [−2.38, −0.13] | +0.14 [−1.49, +2.19] |

The fresh eight-block head gives near-zero hostile and water point changes but loses 0.049 nats [−0.110, −0.004] in reward log score on 64 independent negative anchors. The original head's anchor change is −0.011 [−0.045, +0.012]. The longer four-block fit improved same-state similarity in both replays; improvements in actual follow-on metrics were inconsistent. Separately, initializing a 2W readout from the original eight-block head and adapting it on the fixed cache-free tape improves same-draw agreement from 85.78% to 86.94% at a held-out-selected 650 updates. That control evaluated head fidelity only.

**Recommended measured arm:** run the original eight-block head on the current-only path for gaze. It preserves more of the teacher than the newly trained late readout, with a small measured tracking cost and a 16.4–17.7% overhead across the two chooser denominators. Peak CUDA allocation was 3.109 GiB versus 3.068 GiB. The timing models used P1.5 without AP1's place stores. The world received and learned from real selected fine pixels during every measured training update. This does not establish the same wall-clock overhead in the long-chunk schedule or learning from scratch. The early out-of-memory timing from overlap with a separate GPU smoke was discarded. All figures use the guarded reruns.

Raw outputs are in [timing and same-state decisions](run/tables.json), [native layout parity](run/parity_d8_native.json), [matched-state history intervention](run/history_effect.json), [paired natural replay](run/natural_d8_empty.json), [paired event replay](run/event_d8_empty.json), and [longer-fit validation curves](run/learning.json).
