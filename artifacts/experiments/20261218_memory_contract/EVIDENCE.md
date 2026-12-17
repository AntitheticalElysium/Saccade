# Evidence behind the proposed memory contract

18 December 2026 · base 69cb8fb0 · [Scope](SCOPE.md) · [Walkthrough](FLOW.md)

CPU checks of the existing world and saved histories. No Phase 2 model fit or world rollout. All causal conclusions here are local to the input varied. The lighting tables describe data support, not trained revision behavior.

## 1. What enters the next write?

On the 436 distinct frame requests from [Phase 1](../20261217_phase1_evidence/RESULTS.md), take the real AP1 world 1 checkpoint 10, the captured factual read under the learned blend, and the actual observation, gaze, motion, command, cache, record and predicted belief. Replay the current context pass in FP32 on CPU using shared fresh noise at its ordinary context level. Replace the current read with the empty prior, then replace only the first store's read. All past state stays factual. The untouched repeat has exactly the same context noise. The independent-noise comparison keeps the factual read. Measure the norm of the change in the projected **pending** write, divided by that write's original norm. Entries are median percentages over requests, 373 games.

| Manipulation | Store 0 | Store 1 | Store 2 | Store 3 |
|---|---:|---:|---:|---:|
| Unchanged repeat | 0 | 0 | 0 | 0 |
| Empty only the first store's current read | 0 | 1.94 | 1.55 | 1.05 |
| Empty all current place reads | 0 | 1.94 | 3.07 | 3.55 |
| New context noise | 11.97 | 10.23 | 6.50 | 4.27 |

The first store is captured before its own injection. Each later value and strength changed on **436/436** requests when only the first store's read was emptied. Keys were unchanged. This proves direct feedback into later write content in the existing streaming path. It does not establish stale-content propagation or harm. The effect could help interpret ambiguous evidence. All earlier state and contextual computation were held fixed. Even the first store sees belief and record context. The no-feedback result there is specific to the **current place injection**, not a guarantee of an uncontaminated sensor reading. These are projected-value differences, not accuracy losses. [Results](feedback.json) · [Per-request changes](feedback.npz) · [Implementation](feedback.py)

The training writer additionally detaches its input hidden state. This prevents a gradient to that state through the storage route but does nothing to remove contextual content from the forward value. Weight and value projection parameters still receive within-graph gradients. [Hook](../../../saccade/model.py#L1089) · [Carried state](../../../saccade/model.py#L943)

## 2. How much factual evidence must be stored?

We rebuilt the [percept encoder](../../../saccade/model.py#L100) inputs using the current 3×3 peripheral samples per cell, a single actual full-resolution foveal crop and RGB lighting statistics. A CPU FP32 forward comparison on all 436 real observations (40 different actual windows), plus all 49 fixations of one observation, reproduced periphery, glimpse and lighting exactly. The gradients of a sum of mean squared token values with respect to each encoder parameter also agreed exactly in every tested batch. This check covers this acquisition function and objective, not CUDA equivalence or the future world-training graph. The first attempt had incorrect input scaling and activation order and failed. Matching the implemented order fixed it. [Results](packet.json) · [Implementation](packet.py)

| Alternative representation per observation | Bytes | Decimal MB for 5,000 observations |
|---|---:|---:|
| Reduced periphery, selected crop, six FP32 statistics | 3,534 | 17.67 |
| Encoded p, g and v, FP16 | 3,760 | 18.80 |
| Four projected 82×16 value arrays, FP16 | 10,496 | 52.48 |
| Full sharp 63×63 RGB image, uint8, excluded from the proposed agent | 11,907 | 59.54 |
| One block's 91×256 denoiser hidden activations, FP16 | 46,592 | 232.96 |
| Four such hidden arrays, FP16 | 186,368 | 931.84 |

These are *alternative* payload sizes without indexing, poses, fixation coordinates, commands, timestamps, metadata, terminal observations, gradients or temporary working sets. Current projected arrays are actually cast to FP32 in the writer. Caching those at full precision for every observation would cost 104.96 MB. Sixteen streams of 5,000 minimal sensory payloads would occupy 282.72 MB before overhead. An input pack is sufficient for the sensory encoder, not for reconstructing the entire contextual forward pass without its history. There is no full-system throughput estimate here.

The [learned route](../20261217_learned_place_read/readscore.py#L66) first collapses poses and computes recency from their latest eligible write. In [the Phase 1 donor file](../20261217_phase1_evidence/donors.npz), 566 changed target queries have 8,993 pose assignments but 48,344 underlying eligible writes counted across queries, including uncleared observations. The median is 53 per query and maximum 900. Four had no aligned donor. Preserve the one-to-many mapping from pose to observation times. Per-pose ridge output cannot recover the individual sightings.

## 3. Is night an adequate test of unreliable evidence?

Separate the *source* of an update from the *later observation used to judge it*. In the installed Classic pixel renderer, daylight below .5 enables fresh random static. The pre-tint spatial multiplier is (1−2×light) times a radial mask, clamped at zero. The mask is smallest near the center. Desaturation, tint and final blending follow. Lighting is measured for this audit only. The agent has its sensory measurements, including its learned lighting representation.

[Real-frame checks](sensed.json) use the S1 terrain reader on the 960 DEV games whose full perception outputs were cached in Phase 1. A source change here requires different terrain on consecutive clear views in one life and a later archived return to the new state. Select its first such return. A reader error is evidence about this probe on the real sensor input, not about what another decoder could extract.

| Real AP1 observations at light <.2 | Wrong / total | Wrong |
|---|---:|---:|
| Every sixteenth frame, all clear locations | 13,574 / 222,356 | 6.10% |
| Same reference, four immediately adjacent positions | 26 / 14,021 | 0.19% |
| Same reference, all other positions | 13,548 / 208,335 | 6.50% |
| First observed change | 4 / 2,116 | 0.19% |
| First observed change, adjacent | 0 / 2,084 | 0% |
| First observed change, elsewhere | 4 / 32 | 12.50% |
| First archived test after a change | 250 / 3,226 | 7.75% |

The last two stages use different subsets selected by light at that stage, not a within-site causal contrast. Of 12,264 total changes, 12,134 were adjacent. Under light <.2, the mean static mask was .130 at change observations and .690 at return observations. On the original 310 Phase 1 targets, the corresponding real-reader misses at dark returns were 6/103. The nominal 8% is not a universal source error rate. The broad night results are consistent with problems at the edge of the screen. Terrain, action, player, illumination and screen position covary. We cannot attribute every difference to position.

[Opportunity census](support.py) uses the previously collected persistent trajectories, without rendering or re-encoding them. Compare four source types consisting of a witnessed change and a confirmation, each in light ≥.5 and <.2. Require consecutive clear observations with no life boundary during the initiating step. For each change use the earliest archived return in the new run of terrain with no intervening observed change. A stable control is the last clear source before an archived return with no earlier witnessed change and an agreeing clear sighting on the preceding step. Each matched set needs one record of each of the four kinds. Count the minimum supported number per matching key and sum. These are possible disjoint records, not independent games or identical-history forks. Equal numbers of worlds per player, raw counts. Persistent light levels were archived at FP16 precision.

| Deep dark vs bright source, daylight at return | AP1 DEV | Persistent standard | Persistent three yields |
|---|---:|---:|---:|
| Match previous terrain | 909 | 7,863 | 7,767 |
| Also match action | 856 | 6,750 | 6,536 |
| Also match whether directed at the location and source screen slot | 0 | 127 | 122 |
| Also require the same world | 0 | 4 | 4 |
| Match terrain, action, direction relevance and slot, one clear new sighting only, worlds may differ | 0 | 2 | 2 |

There are 17,128 deep-dark first changes in the three-yield sample with an archived return. Only 676 of them meet the strict passive definition. Of those, 373 have a daylight return and 14 have only one clear updated sighting before that daylight return. The counts measure opportunity. Even a single clear sighting can be easy to decode. At the broader <.5 threshold there are 315 matched sets with daytime targets, action, aim, previous terrain and source slot, 7 under the single-sighting restriction. Confirmation sampling differs from change sampling. Other choices of a control could improve overlap. The counts measure support under these definitions. [DEV](dev.json) · [Standard](origin.json) · [Three yields](yield.json)

**Decision.** Keep darkness as a natural stress test alongside obstruction, failed commands and stable views. Separate source darkness and test darkness, match position and report actual source readability. A bad view of a still visible surface and a clear view of a different foreground object are different inference problems. If a stronger test is needed, first check repeated same-state observations under different legitimate sensor noise, including a later clear reveal. A synthetic occluder need not be the first recourse. None of these labels belongs in the training inputs.

## Reproduction

Use the existing [Phase 1 caches and observation history](../20261217_phase1_evidence/REPRODUCE.md) and [persistent-world CPU replays](../20261217_revision_design/REPRODUCE.md). Invoke from the repository root. Intermediate observation rows in run/ are ignored. Rebuild in a fresh directory when inputs differ.

```sh
d=artifacts/experiments/20261218_memory_contract
export PYTHONPATH=. JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in feedback packet support observe flow
do
    .venv/bin/python -B "$d/$stage.py"
done
.venv/bin/python -B "$d/verify.py" --full
```

The quick verifier without --full checks the stored feedback, sensor summary arithmetic, support monotonicity and Phase 1 donor count with NumPy alone. The full verifier independently recounts all bright-target, deep-dark matched support entries in the table from the local rows using separate multisets.
