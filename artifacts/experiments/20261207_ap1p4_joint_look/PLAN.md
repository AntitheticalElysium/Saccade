# AP1-P4 joint eye and look token

This arm starts from V4's `ckpt_10.pt`, at global **7,813** and 12,802,048 frames. It carries forward the world weights, Adam state, streams, RNG, recurrent carry, belief cache and capped and clean records. It keeps the original corpus, 64-step chunks, soft CAER, and the previous fixed 5e-5 world learning rate. The checkpoint source digest is pinned in the runner.

## Look token

One learned AP1 look token attends to the 49 overlapping windows of the shared, pre-crop physical features. Those features already depend on the predicted belief and spatial record. The token supplies scene context to each candidate window's joint-outcome and future-visual predictions. It reads a one-way branch off the physical stream and no world token reads it back. Its training reuses the cached counterfactual credit examples and the eye's own optimizer. This implements the read-only look decision at the physical boundary. The earlier Dec 2 token traversed the blocks with their physical keys and values. The readout placement here preserves the current streaming path and gives the token a direct supervised label. The motor policy is a later integration. [Dreamer 4, §3.3](https://arxiv.org/html/2509.24527#S3.SS3)

The previous reward-only label buffer is replaced. We bootstrap with the canonical 49-look teacher for equal normalized joint-outcome and visual credit, and use four looks in ordinary online teaching after bootstrap. Half the sites retain uniform sampling. The other half stratifies by the observed next reward bin and continuation. In the matched site-budget replay that raised terminal opportunities from 12 to 557 by update 3,500. The confirmed terminal bank from the prior regraded run and its independent acquired-history guards stay in use. At 500-update checkpoints the eye can advance one rung through 20, 40, 60 and 80 percent if the guards pass.

Keep the world corpus fixed for a comparable run. Extra event coverage comes from the eye's teacher sites and the terminal judge. The sampler enriches game-over sites and rare rewards. A life loss with zero reward and continued play stays in the ordinary joint bin, which is why death and READY are judged separately. Test world-corpus changes if those failures persist at the review. The separate `window` fallback starts from the same V4 checkpoint with joint credit, the same sampler and the same qualification, and changes only the eye readout.

## Review and resume

The full planned budget is **5,000** additional updates. The first approval starts only **1,500** of those updates. The trainer stops at global **9,313** and 14,338,048 frames after publishing the numbered checkpoint, `latest.pt`, and its monitor. The full recipe and LR schedule are already set at launch. The review receipt checks the saved world optimizer, streams, RNG, carry, both records, eye optimizer, label history and gaze trace. Resume uses the same directory and full budget and preserves the source state.

For review, compare the matching old 1,500-update checkpoint and evaluate the held-out steering forks, acquired reward and terminal guards, actual death and READY behavior, late actors and uninterrupted play. Report the served gaze rung and its actual exposure. That makes a shadow-only run visible. Use the result to decide whether to finish. The old run improved latent loss late, while steering was nearly level between 2,500 and 4,000. Choose 5,000 initially. A 6,000 budget is available before starting a new directory and costs about another 1.6 hours at the measured rate. The existing evidence does not justify that extra budget upfront.

The review checkpoint is `run/look/ckpt_28.pt`. The runner emits `through_1500.json` with the exact saved digest and frame counts by served mixture. Refit the checkpoint's reader and run the existing judges in a separate review directory after the pause:

~~~sh
arm=artifacts/experiments/20261207_ap1p4_joint_look
ckpt="$arm/run/look/ckpt_28.pt"
.venv/bin/python -m artifacts.experiments.20261207_display_bundle.bundle "$ckpt" jointlook1500
.venv/bin/python -m artifacts.experiments.20261207_ap1p4_joint_look.review \
  "$ckpt" artifacts/experiments/20261207_display_bundle/run/jointlook1500/display_ghosts.pt \
  "$arm/run/look/review_1500"
~~~

The old comparator is `20261207_ap1p4_finetune/run/regraded/ckpt_28.pt` at the same global update. Run the same judges with a reader refitted to that file if its current bundle differs.

To isolate the look token after world adaptation, compare against the separate `window` arm through the same 1,500 updates. Both arms use the same teacher, data, sampler, CAER and publication guard. The old checkpoint also differs in teaching signals and release history. Report exposure alongside gameplay: if both candidates are still in shadow, their world results have no learned-gaze intervention to compare. Use the actual paired gameplay and acquired-history measures, rather than training loss or bootstrap fit alone, to choose a head.

## Preflight

The real [staging check](checks/stage.json) preserved all source world weights exactly and staged the run at global 7,813. The [frozen GPU check](checks/preflight.json) scored 16 sites with all 49 looks, fitted the new token, and round-tripped its candidate, published head, optimizer and gaze history through the checkpoint. With a test fixture promotion, the first resumed chunk chose the same 1,024 windows and reproduced their probabilities. The real grader also scored a small held-out reward slice and two terminal roots with paired draws. The fixture is a save-and-load test and makes no qualification claim. It made zero world-weight updates. The [demo check](checks/demo.json) passed all 12 scripted directional inputs with the published eye.

## Matched prelaunch head comparison

The historical Dec 2 look token trained for 3,000 updates on Craftax and collapsed to one bottom-left HUD window. It used a different token placement and information-gain objective. The small later look-query prototype also used a different head and compared it against mean pooling. The direct test here used the exact production token and plain window scorer. Both saw the same 600 native V4 training sites from 185 episodes, including 20 terminal sites, with all 49 alternatives. The frozen collection took labels each chunk to shorten the test. Both were fitted with the same canonical targets, optimizer recipe and fit budget, over three paired initialization seeds. The world received zero updates.

Across 192 held-out common-history sites at 20% learned looks, the all-site look-minus-window joint outcome means ranged from −0.000104 to +0.000001 nats. Visual differences were below 0.00001 nats per scalar in magnitude. The common-history tape has only four terminals, so the separate terminal bank is the important check.

| Terminal continuation at 20% on acquired histories | Look vs uniform | Window vs uniform | Paired look minus window |
|---|---:|---:|---:|
| Monitor, 32 roots | −0.00429 | −0.00523 | +0.00094, lower bound −0.00848 |
| DEV, 64 roots | +0.00381 | +0.00694 | −0.00312, lower bound −0.01062 |

One-sided episode-clustered 95% lower bounds versus uniform on the monitor were −0.01248 for the token and −0.01224 for the scorer. Both fall short of the production terminal margin of −0.01005 in this frozen test. This check used one fitted seed for the acquired-terminal replay and 64 DEV roots rather than the production bank's 100. It does not qualify either head. There is no reliable token advantage yet. The guard stays in place, and the joint-window arm remains the exact architecture control. [Paired data and measurements](checks/paired_eye/comparison.json)

## Commands after approval

~~~sh
# Inspect the exact recipe without staging a checkpoint or loading CUDA.
.venv/bin/python -m artifacts.experiments.20261207_ap1p4_joint_look.train --describe

# First approved segment. This stops at the review boundary.
systemd-run --user --unit=saccade-ap1p4-joint-look-review --same-dir \
  -p MemoryMax=22G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=3 -p StartLimitIntervalSec=12h \
  bash artifacts/experiments/20261207_ap1p4_joint_look/run.sh review look 5000

# Separate approval after the review. This resumes the same state.
systemd-run --user --unit=saccade-ap1p4-joint-look-finish --same-dir \
  -p MemoryMax=22G -p Restart=on-failure -p RestartSec=120 \
  -p StartLimitBurst=3 -p StartLimitIntervalSec=12h \
  bash artifacts/experiments/20261207_ap1p4_joint_look/run.sh finish look 5000
~~~

Use `review window 5000` in a separate unit for the joint-eye fallback. The launcher shares the previous fine-tune's GPU lock and exits if the GPU is occupied. Neither launch is scheduled by this setup.

## Authorized overnight handoff

The first segment still stops at the durable 1,500-update review checkpoint. The separate handoff waits for that service to exit and verifies an actual no-op restore at the same cutoff. It then stages a new continuation directory, `run/look_scheduled`, with the same weights, optimizers, recurrent state, RNG, stream cursors and exposure history. The exact source review checkpoint is preserved.

If the 20% mixture did not qualify by update 1,000, the continuation serves 20% from update 1,500, 40% from 2,500, 60% from 3,500 and 80% from 4,500. If it qualified by 1,000, the remaining boundaries are 2,000, 3,000 and 4,000. Any higher already-qualified share at the handoff is retained. Holds between the scheduled boundaries keep the same served candidate. The release diagnostics still run. `eye_schedule.jsonl` distinguishes changes backed by a passing guard from changes mandated by the exposure schedule. The continuation stops at 5,000 total additional updates.

The one-off runner for this authorization is `after_review.sh`. Its progress, resume-check output and training diagnostics are in `run/look_scheduled.log`. It refuses to continue from a missing or invalid review checkpoint.
