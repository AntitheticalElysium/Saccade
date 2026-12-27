# Is it worth feeding the complete visual correction back while learning?

The [first continuation](AT_CHECKPOINT.md) turned on movement confidence only. A single-derivative visual calibration with a trust check is a distinct, stronger use of the image. It works in hindsight, so test the missing direction of causation. Would exposing the learning world to its corrected addresses change what it subsequently learns?

- Reuse the same update 896 transfer and unmodified 256-step shadow continuation. One new branch only. Estimate the likelihood calibration and the signed travel response on exactly the same 96 previously seen TRAIN worlds using the 896 snapshot and its own outputs. The 1,024 endpoint's parameters are excluded. No recourse to held-out position, depth or estimated trajectories from the future. Fit the already selected **one transition** derivative and condition it with the same prior. Retain the information-weighted movement summary from [the tail study](EVENT.md). No special cases. All three interventions are enabled for the additional training updates, so this comparison does not separate their individual contributions.
- Keep the paired 64-step, eight-stream schedule, optimizer and saved stream state, ordered derivatives, head losses, image lesson, movements, disturbances, exposure and later look tape identical. Charge elapsed time against shadow. Preserve the forecast computed before the current view, use the gain to modify the just-completed step on receipt of that view, and pass the measured movement unmodified to its original field and target. Detach the signed update. The activation is an intervention during learning, not a new gradient source for the range model.
- At evaluation offer the same full cue to **both** branches. Compare the same 24 and 72 development cohorts with clean and impaired movement, for address score, tails and G1. Compare activated to its own count-only and wrong-evidence references on 24. Keep the frozen check as an independent question. Require actual evidence of an advantage during development before preferring this addition to leaving it in shadow. Treat a two-point loss in placements or a 1% G1 loss versus the same cue applied at read time as material. Preserve all outcomes. No new long launch and no adjustment to learner or calibration from these scores.
- The device clock is for the current RGB and localization learner with the option of applying confidence. An expensive additional correction in training will not be included in a thirteen-hour claim without a separate measured price and active implementation.

## Preflight

[The training branch](during.py) loads its own snapshot's range weights and replays the same synthetic instrument on the original 96 TRAIN walks used for the confidence estimate. It uses the signed derivative coefficient fitted from those specific views. [Three constants](gain_896.json)

The earlier evaluation-only routine reconstructed the pre-observation pose while publishing detached records. Reusing it for training without a change would also detach the prior loss. I explicitly retained that derivative while keeping the actual published values and the immediate optical response detached. [A neutral zero-response pass](neutral_step.json) matches the input model's forecast, posterior, loss and image exactly, with gradient discrepancies of 0.00000020 for the model and 0.00000025 for the camera, relative to the unmodified derivatives. Turning on the real correction changed the predictions and derivative. The [256-step transfer test](during_check.json) also passed, including the reset and future interventions. No ambient behavior of the last three image pairs is allowed to alter the prior for the current one.

## Developmental result

**Leave this adjustment off while learning.** Both worlds received a physical location lesson from the start. Both used the same three Mamba rounds to compare the observed scene with memory. The only manipulation after the common snapshot was whether the *additional* estimate of reliability, its sensitivity to actual motion and the signed visual travel update affected the subsequent training episodes. At evaluation both were offered that correction.

| Cohort | Both active in training and test | Additional adjustment at test only | Training effect, points | G1 change |
|---|---:|---:|---:|---:|
| Initial 24, drifting | 24.44% | 26.15% | −1.71 [−2.78, −0.58] | +0.236% |
| Other 72, drifting | 24.44% | 25.82% | −1.39 [−1.88, −0.90] | +0.239% |
| Initial 24, precise | 69.12% | 69.00% | +0.12 [−0.08, +0.34] | +0.147% |
| Other 72, precise | 69.33% | 69.31% | +0.01 [−0.19, +0.21] | +0.133% |

These count the newest eligible sample landing in the right cell. Positive G1 change means higher loss. The paired estimates resample whole mazes. On the other 72, mean position error for the impaired instrument rose from 1.151 to 1.187 m [+0.021, +0.053] and returning-cell error rose 0.135% [−0.060, +0.329]. At this scale the observed differences fall inside the specified practical margins. The direction on impaired placements agrees with the earlier simpler intervention. The first 24 do not rule out a loss of more than two points.

The [training histories](complete.json) and [comparison](shadow.json) have the same digests of recorded evidence and random state, the first same G1 and the same schedule. The two exercises took 170.34 s versus 168.05 s over 256 further updates with eight streams of 64, 131,072 observations. This does not measure a large active eye at 256, or an all-night gain. The earned conclusion is that these extra computations **can wait**. The additional calibration is not necessary to train the camera. The two continuations share a particular starting model, rate and uniform fixation tape. We do not know whether the difference grows, vanishes or reverses with a mature learned eye.

[Original panel](training_gain.json) · [Other mazes](training_gain72.json) · [Transfer checks and analysis](during_stats.py) · [Version used in development](during.py)
