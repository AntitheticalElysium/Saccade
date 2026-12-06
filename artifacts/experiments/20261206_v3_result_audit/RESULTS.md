# Final v3 result audit

## Questions and controls

Freeze both final worlds. The first question is whether v3 improved key control at an exact right-angle decision. Recompute the saved v2/v3 traces against the sealed engine trajectories, keeping missing reads in the denominator. Resample paired episodes, check threshold sensitivity, and run each checkpoint's archived position reader on the actual first RGB observation of each counterfactual branch. This removes the model prediction error and tests the readout on these precise branches.

Separately measure the 80%-learned frozen eye against uniform under v3, with twelve factual acquisitions under each policy before generation. That isolates gaze for fixed world weights. The official v2/v3 trajectories and the eye trajectories use separate warm states, seeds, CPU/GPU execution and reader fits. Compare within each experiment.

The independent CPU repeat evaluates two new common-noise draws per sealed root and both first command choices. Its stopped-at-coarse sampler is required to reproduce the native sampler before using it on the full panel. It tests the native v2 and v3 contracts and swaps only the current direct denoiser-record input from noisy to raw under the fixed v3 checkpoint. Training attribution remains unavailable. A matched 48-frame factual prefix check in both worlds probes the gap between the late held-out roots and the short branch-store episode age. These inference tests leave all world and eye weights fixed.

## Checkpoint and fitting provenance

v3 checkpoint 10 has **7,813 updates and 12,802,048 frames**. Its final save and final monitor both landed. SHA-256 is `a6423a9b22aac1118c42547b452157b7d66f804112683c45b96d1e65ce63c5be`. Monitor G1 is 0.002195 versus v2's 0.001923 at the same budget, roughly +14%. The native monitor paths inherit different record-conditioning contracts. This statistic is subsidiary to the common engine panels. The v3 bundle adds branch data, a denoiser record written with the noised history, and the linked persistent history and bootstrap teacher changes. A matched budget does not separate those changes.

The frozen fit completed at 11:34 Sydney time. It made the agreed 49 reward and four visual comparisons on each training scene, then CAL selected the 176-episode nested fit over the 512-episode fit. The corresponding reward and visual gains on CAL were +0.00313 and +0.000111 for 176, versus −0.000985 and +0.000024 for 512. On 64 independent common-history scenes the selected eye improves next-reward log score by +0.01316 [+0.00276, +0.02569] nats versus uniform, including +0.0443 [+0.0064, +0.0861] on the 16 selected uncommon-reward scenes. Visual change is −0.000088 [−0.000231, +0.000019]. Terminal continuation is −0.0173 [−0.0348, +0.0004] on 16 selected terminal scenes. They are separate prediction objectives. The smaller checkpoint-specific eye was selected without steering outcomes.

[Final training log](../20261206_ap1_pacman_v3/run/world/log.jsonl) · [CAL selection](../20261206_saccade_cpu_cost/run/final/head_selection.json) · [Common-history eye scores](../20261206_saccade_cpu_cost/run/final/common_history.json).

## Steering at the decision frame

| Sealed result | Native v2 | Native v3 | Paired change, 95% episode interval |
|---|---:|---:|---:|
| Exact first turn direction | 49/96 | 31/96 | −18.75 points [−31.25, −6.25] |
| Exact first straight direction | 63/96 | 60/96 | −3.13 [−13.54, +8.33] |
| Both first directions right | 32/96 | 10/96 | −22.92 [−33.33, −12.50] |
| Actual branch RGB, both directions read right | 86/96 | 86/96 | Same count |

On the turn command, v3 goes the straight way 29 times rather than 13, stops 14 times rather than nine, and moves at median 0.63× the engine speed over readable predictions rather than 0.81×. These are first-frame results from real history. At that instant a persistence baseline scores within 8 px on all 96 roots. The copy baseline therefore supplies no steering evidence despite its perfect first displacement tolerance. The exact raw RGB reader controls recover similar first-motion scores.

Later outcomes differ by branch. At frame 5 the v3 gains on release and late-key branches are +25.0 and +24.0 points, with bootstrap intervals above zero. At frame 16 they are +11.5 [3.1, 19.8] and +21.9 [12.5, 31.2] points. Immediate-turn endpoint accuracy at frame 16 changes by +1.0 [−9.4, +12.5] points. The v3 improvement in following some later paths does not transfer to immediate steering. Reader floor and paired intervals come from the same sealed roots and are conditional on the trained world seed and archived draw.

[Matched scoring and factual readout ceilings](paired.json).

The both-directions comparison is stable across the twelve combinations of direction cosine 0.65–0.95 and speed floor 1–2 px. The v3 point deficit ranges from 17.7 to 26.0 points and every marginal interval excludes zero. On the paired roots with all four reads, the median projected turn-versus-straight separation is 40.4% of the engine's for v2 and 15.4% for v3. That magnitude comparison is descriptive. The paired mean contrast has a broad interval due to large errors. The sign is correct on around nine of ten readable pairs in either world, which is consistent with a weak action response rather than an action input that has no effect.

On 88 roots where both turn predictions are readable, the median first-speed ratio moves from 0.804 to 0.608. The median of per-root changes is −0.206 [−0.406, −0.009]. The late-arm endpoint gain does not establish a later turn at the correct moment. On the 74 late branches where the engine actually attains the keyed heading and moves, v3 matches the direction on that frame in 23 cases versus 26 for v2. Requiring the prediction to be within 8 px immediately before that motion gives 17 versus 20. The frame-16 endpoint gains still occur on true-turn roots (21 vs 7), plus seven roots on which the engine never made the delayed turn. [Matched speeds](speed.json) · [Late decision-frame audit](late_motion_engine.json).

## Which evidence is actually in the branch store

The optimizer's 1,000 roots do contain Claude's two turn and three straight headings at the nominal pivot. Their histories differ. The 'early' arm never shares the same *commands and states* through the pivot's preceding observation, and only three early arms share the same observed states across that prefix. With identical predecision history, the accepted corpus presents one keyed turn and three straight headings per root, across different commands or future schedules. This is a real imbalance in observed motion conditional on the preceding history. Distinct commands still have distinct supervised targets. Counts cannot show that the imbalance caused the regression.

The packed decision observation is at episode index 49 in all 5,000 branches. On the sealed panel the median full-history age is 412 and the 10th–90th range is 141–1,042. Only 3.82% of training observations are branch suffixes under the intended mix. The exact pivot accounts for about 0.24% of all observations. The actual first turn-versus-straight images differ at a median 0.24% of RGB pixels at a 16-level tolerance, with a median two of 81 cells containing at least 1% visibly changed pixels. These describe how localized the counterfactual evidence is. None of them diagnoses how much gradient reached action conditioning. The 48-frame CPU screen tests whether merely presenting near-training-age history closes the world comparison.

[Packed action audit](branch_balance.json) · [Pixel difference census](visual_action_eda.json).

## Inference interventions and midpoint

The independent native four-step CPU replay on the full factual histories reproduces the regression. Across two paired draws per root, first-turn successes are 47/44 for v2 and 37/30 for v3. Both-command successes are 29/32 versus 11/10 (31.8% vs 10.9% pooled). The deficit is −20.8 points [−28.6, −13.5]. The absolute scores differ slightly from the other seed and backend, while the principal result survives. Both checkpoints match the pinned hashes in this replay.

With v3 fixed, replacing its current direct denoiser record with the clean record gives 34 and 29 right first turns across two paired draws versus 37 and 30 from the native noised read. Both-command successes are 7 and 10 versus 11 and 10. The difference on the latter is −2.1 points [−4.7, 0.0] across roots. Noisy K/V, factual perception and Mamba's raw belief were shared. This rules out a simple inference-time recovery by just changing that read. It says little about the model a different record contract would train.

The 48-frame matched screen yields v2 50/46 and v3 38/31 right first turns across the two draws. Both-command success is 25/27 versus 14/12, a paired v3 deficit of −13.5 points [−20.8, −6.3]. Relative to its own full history, truncating v3 improves both-command success by 2.6 points [−1.0, +6.3]. The age difference is measured and by itself is insufficient to close the steering gap.

At the midpoint, under the same 48-frame screen and two draws, right turns go from 26/25 to 38/31 by the end for v3, versus 40/33 to 50/46 for v2. That is +9.4 [4.2, 15.1] and +12.0 [7.3, 16.7] points respectively. The screen uses a common final reader within each world. On exact RGB branches, the reader gets both directions at 85/96 for midpoint v3 and 80/96 for midpoint v2, versus 86/96 each at the end. This supports a second-half gain on this screen, with a modest reader-drift limitation, and does not measure the slope near the end. Extending the same schedule remains unproven as a way to close the gap.

[Independent full-history rerun](cpu_first_step.json) · [Midpoint screens](halfway_screen.json) · [Factual midpoint reader checks](halfway_final_reader_floor.json).

## Frozen eye

| v3 only | Uniform | 80% learned | Learned minus uniform, 95% episode interval |
|---|---:|---:|---:|
| Exact first turn direction | 35/96 | 33/96 | −2.1 points [−6.3, +2.1] |
| Exact first straight direction | 55/96 | 53/96 | −2.1 [−6.3, +2.1] |
| Both first directions | 13/96 | 14/96 | +1.0 [−2.1, +5.2] |
| Turn branch within 8 px at frame 16 | 21/96 | 17/96 | −4.2 [−10.4, +1.0] |

The eye changes actual acquisition. On first turn frames with a readable dreamed actor, the learned eye covers Pac-Man on 41.6% versus 11.2% under uniform. The first look differs on 95 of 96 turn roots. Over all readable turn frames it covers the dreamed actor on 38.6% versus 14.5%. Entity labels are a readout. The stronger acquisition and factual next-reward score do not establish a navigation benefit. Some release and late-key horizons favor the eye, but the immediate-turn primary does not. The event result is reported separately from steering.

[Sealed eye steering output](../20261206_saccade_cpu_cost/run/final/steering.json) · [Realized eye coverage audit](dream_fixation.json).

## Event scorer checks

The archived roots still identify the intended events on the corpus used by both worlds. All 80 death roots have death and READY! in the scored interval. All 80 energizer roots have an energizer in its registered window. None of the 302 controls contain a corresponding event. A factual READY! readout control recovers 40/40 READY! observations with v3 and 38/40 with v2, with zero false calls on 44 active-play frames for either model. The earlier separately fitted v3 frightened reader has 98.6% factual recall and 0.17% false positives per factual frame. These floors check the readout and do not measure event generation. The event replay uses the archived fixed horizons, including continued generation after simulated death, to observe READY!.

[Archived root provenance](event_roots.json) · [Factual READY! readout](ready_reader.json).

## Completed frozen-eye events

| Event scored on v3 | Uniform | 80% learned | Learned minus uniform, 95% episode interval |
|---|---:|---:|---:|
| READY! after death starts | 17/80 | 12/80 | −6.3 points [−16.3, +2.6] |
| Frightened ghosts after energizer starts | 50/80 | 49/80 | −1.3 [−8.0, +4.8] |
| READY! in event-free controls | 14/302 | 13/302 | −0.3 [−1.7, +1.0] |
| Frightened ghosts in event-free controls | 85/302 | 86/302 | +0.3 [−1.0, +1.7] |

For the event-minus-control contrast, learned gaze changes READY! selectivity by −5.9 points [−16.1, +3.4] and frightening by −1.6 [−8.5, +5.1]. The matched event test gives no evidence for an improvement. The frightened readout has a high factual frame accuracy, while the generated control trajectories frequently display frightened ghosts. That distinction matters when interpreting the raw 50/80 score. The direction of the READY! result is consistent with worse termination/continuation on the small common-history panel, but the event contrast is imprecise.

The CPU queue finished at 13:23 Sydney time with the same pinned final world, completed steering and event hashes, and no world updates. Claude's junction and held-reversal reruns had no completed report in the checked v3 run directory as of this read. The sealed results and independent CPU repeat above are available. I would retain v2 for the current steering reference and hold the world eye fine-tune. A data-only run keeping the v2 record and teacher contract would split the v3 bundle while testing whether the existing branch exposure helps control.

[Completed event panel](../20261206_saccade_cpu_cost/run/final/events.json) · [Event-minus-control contrast](event_selectivity.json) · [Queue completion](../20261206_saccade_cpu_cost/run/final/progress.json).
