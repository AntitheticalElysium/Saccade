# AP1 gaze supervision and update schedule

## What the frozen tape supports

The current-frame eight-block feature tap is the one selected in the previous eye-depth run. Here the original score model is re-fitted on measured counterfactual labels. On each of four seeds, the random sets of 2, 4 and 8 alternatives are nested. They stay fixed across the 700 fitting updates. The fitted head predicts differences in held-out next-reward and fine-image log scores, using the within-sample centering that estimates the relative value of a crop. The 49-look arm sees all alternatives. The test uses new independent fine probes and the native full sampler. Bootstrap intervals pair the mean over seeds by physical episode. They do not quantify variation over newly trained worlds.

| Alternatives per source, all 673 TRAIN sites | Regular future-fine log score vs chooser | Rare negative next-reward log score vs chooser |
|---|---:|---:|
| 2 | +0.00083 [+0.00022, +0.00148] | +0.003 [−0.022, +0.029] |
| 4 | +0.00089 [+0.00033, +0.00149] | +0.029 [+0.003, +0.056] |
| 8 | +0.00102 [+0.00047, +0.00163] | +0.041 [+0.012, +0.078] |
| 49 | +0.00099 [+0.00036, +0.00165] | +0.039 [+0.002, +0.087] |

Regular future-fine units are nats per RGB scalar. Reward units are nats per outcome. The original training tape is event-enriched. At four alternatives, 512 regular TRAIN requests with five negative outcomes give +0.00095 [+0.00037, +0.00158] visual gain and −0.007 [−0.030, +0.015] negative reward gain. An equal number of requests randomly retained from the enriched tape, with 126 negative outcomes, give +0.00102 [+0.00048, +0.00158] visual and +0.033 [+0.008, +0.060] negative reward. The paired rare-reward difference is +0.040 [+0.012, +0.072]. This is a count-matched cohort comparison. It establishes the importance of the training distribution in this tape, with scene composition and event prevalence changing together.

At four looks, every seed's visual point estimate beats the previous chooser and the global same-frequency control on the enriched tape. Every seed is below the independently validation-selected strongest fixed look on the same future-fine metric. Better visual scores than a weak baseline alone would be insufficient to show context-dependent sensing or to switch an immature AP1 policy. The analysis covers fixed sensory histories, not a new recurrent policy's behavior or a changing world's training.

## Pricing fresh supervision

CUDA-synchronized resident real-history forward on the P1.5 teacher. Timed work includes recomputing the native eight-frame temporal context, acquiring each of the actual alternative crops from the recording, branching the Mamba and denoiser state and scoring one independent next-fine probe and the actual recorded reward. Inputs, branch noise, action and future target are matched. Permuting the alternatives passes the paired output tolerance. The gaze features already exist in the selector and are outside this benchmark. World optimization, host loading, capture of training-time state and AP1 place integration are outside this benchmark.

| Sites per batch | 2 alternatives | 4 alternatives | 8 alternatives |
|---|---:|---:|---:|
| 8 | 62.2 ms | 66.6 ms | 91.7 ms |
| 16 | 89.7 ms | 113.8 ms | 161.7 ms |

The 16-site four-look batch used 1.61 GiB alone. At one such batch per 4,096 observed frames, 25.6M training frames would add about 12 minutes of scoring at that measured pace. That corresponds to 28.4 ms for each 16-stream x 64-step update on average, or one scoring batch per 256-step update. Adding that estimate to the previous 2.941 s eight-block selector-plus-world update gives 2.970 s, 18.8% above the 2.499 s faster chooser. This is component arithmetic on P1.5, with the old chooser denominator. It is unverified as AP1 end-to-end timing or as overhead versus a uniform-only world. Budget a measured AP1 integration smoke at both chunk shapes before launch.

## Proposed AP1 controller

- Use the selected current-frame eight-block readout and one actual crop per frame. Run the ordinary world losses on the true acquired history. A newly initialized world gets its own head and calibration. Start with the final projections at zero and use the stream's uniform fixation while the world learns. Use the existing 1.024M-frame world LR warm-up as the earliest release checkpoint for a pilot. Collect current-model labels in the latter part of warm-up. Release requires held-out evidence on an independent probe, including a context-sensitive control and a rare-outcome guard.
- Advance one persistent head optimizer throughout AP1. For the first pilot, score four uniform distinct counterfactual windows on 16 sites per 4,096 real frames, accumulate a training batch across successive scoring batches, and update between rollout chunks. Preserve fresh natural sites and reserve some head-label slots for underrepresented recorded outcomes, expressed through the existing reward bins. The initial allocation and training ratio are pilot parameters. Outcome sampling applies only to the head tutor. Ordinary replay and world-model optimization keep their own sampling.
- Score real (t+1) evidence after the recorded action at (t), on the same sampled future probe window, prefix, next coarse conditioning and noise across each group. Subtract the within-group mean for each target and apply channel scales fitted from TRAIN. Learn from detached prediction scores and detached pre-look features. Head features and branch targets must use the same world snapshot. Score them before changing world weights and log their generation version. The predictor keeps learning from actual real crops while the head changes its acquisition distribution.
- Start by holding the active head constant for a single rollout chunk. Fit and publish incrementally at a batch boundary, with the existing 20% uniform floor once active. Persist head/optimizer, normalizers, world-frame credit budget, sampling RNGs and traces. Make updates in place so CUDA graphs read the current weights. Strict reset and next-frame eligibility, and a branch-isolation test, belong in the integration smoke.
- Put the controller at the existing prepare/learn/checkpoint boundary. P1.6's checkpoint refresh recomputes the old world-error cache. It is distinct from the older chooser's persistent optimizer. Keep checkpoint evaluations and a rollback snapshot. Use the periodic refit as a matched control if the continuously updated policy shows drift or variance.
- AP1's four place stores remain part of full-world scoring. Its current glimpse cannot enter the fast weights before the temporal delay, so the one-step alternatives can share the place read values computed from the same past. Crop geometry changes the placement of fine read tokens and the belief and temporal branches. Reuse the shared place values at each time with branch-local fine reads. Verify this contract and price the cost against the actual memory-enabled path. A longer horizon would need its own analysis of the write boundary.

A short matched AP1 study should check scoring and replay at both chunk shapes, then compare persistent updates against head held between refits on equal label and optimizer budgets. Keep the uniform control for the visual, reward and world checks. Logs should support held-out context shuffle and strong fixed-look comparisons, retained coverage, reward and visual accuracy on actual acquired histories, chronological stability and measured throughput. The warm-up cutoff and change to actual gaze are decisions to test on AP1. Frozen P1.5 tape results cannot choose the optimal AP1 update cadence.

[Paired supervision aggregates](run/aggregated.json) · [Four-seed details](run/supervision.json) · [Regular-only cohort](run/supervision_regular.json) · [Count-matched cohort](run/supervision_matched.json) · [Measured credit timing](run/credit_cost.json)
