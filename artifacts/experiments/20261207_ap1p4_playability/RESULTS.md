# First 500 CAER updates and demo playability

CPU-only check. Both worlds use uniform gaze, their native capped record, the same real prefix, recorded commands and seed for each replay. The early fine-tune had learned the eye only in shadow. The diagnostic uses v4's existing display reader directly on both worlds' tokens. Judge its factual transfer separately for each field. No renderer or game engine feedback is supplied during generation.

One long replay uses v4 DEV episode 4, prefix 96 and seed 1205. Treat it as a matched diagnostic replay, separate from the rendered preview. Six additional starts are picked by fixed permutation of DEV episodes with active play across their 16 target frames. Actual actor presence is defined by the existing pixel judge on the corresponding real frames. Once the dream diverges, agreement is a factual-replay score rather than a counterfactual game-state label.

| Check | V4 | 500 updates |
|---|---:|---:|
| Long replay, missed Pac-Man when visible in actual play | 88/117 | 3/117 |
| Long replay, longest missing run in actual play | 49 frames | 2 frames |
| Long replay, Pac-Man within 8 px of the real position | 8/117 | 27/117 |
| Long replay, missed visible named ghosts | 199/227 | 61/227 |
| Long replay, named-ghost appearance/disappearance count | 26 | 38 |
| Six short replays, missed Pac-Man when visible in actual play | 48/79 | 27/79 |
| Six short replays, missed visible named ghosts | 61/79 | 46/79 |
| Six short replays, named-ghost appearance/disappearance count | 26 | 35 |

The shared reader sees Pac-Man on 115/117 factual active frames on the long v4 replay and 113/117 with the step-500 encoder. It sees the named ghosts on 227/227 and 226/227 factual targets. The phase head transfers poorly. It misclassifies 7/117 factual active frames under the v4 encoder and 101/117 under the new encoder. Presence estimates are useful as a transfer screen. The resulting scene is unqualified for display until its phase readout is checked or refitted.

The long replay's uniform gaze moves on 146/149 transitions for both worlds. At the demo's 10 frames/s that makes the outline move nearly every frame. The active learned mixture can change that behavior after release. The current eye gate does not score dwell time.

[Per-start readouts](summary.json) · [v4 replay](v4.json) · [500-update replay](step500.json).

A separate CPU phase probe fits a linear ridge reader on factual step-500 TRAIN tokens. On the long factual DEV replay, active frames correctly labeled as active rise from 16/117 with the old phase head to 105/117 with this diagnostic refit. On the generated replay, the refit labels 86/117 corresponding frames active. This confirms a material reader-transfer problem and leaves material phase error in the dream itself. It is a phase-only probe, separate from the full remake display bundle.

[Fresh phase probe](phase_probe.json).

## Checkpoint at 1,000 updates

The 1,000-update world was replayed with the same starts, commands, seeds, uniform gaze and v4 sprite readers. On the long replay, Pac-Man misses went from 3/117 at 500 to 66/117 at 1,000. The longest disappearance rose from 2 to 13 frames. Named-ghost misses stayed at 61/227 and apparent named-ghost switches rose from 38 to 90. On six shorter starts, player misses rose from 27/79 to 33/79 and ghost misses improved from 46/79 to 38/79. The old sprite readers still found Pac-Man on 109/117 factual frames and the named ghosts on all 227 factual targets in the long 1,000-update replay. The phase reader needs a checkpoint-specific refit before either continuation is qualified for display.

On the first 32 sealed DEV roots, using the common v4 tracker and two matched draws, both commands were right in 12/64 for v4, 22/64 at 500, and 16/64 at 1,000. The 1,000-minus-500 difference was −9.4 points [−20.3, +3.1]. On factual tokens the transferred tracker read both directions correctly on 27/32 roots at 500 and 22/32 at 1,000. This screen favors 500 for a demo candidate and leaves native steering differences unresolved pending checkpoint-specific trackers on the full panel.

[1,000-update replay](step1000.json) · [Paired steering screen](steering_screen.json).

## Checkpoint at 1,500 updates

The same uniform-gaze replay, using the original v4 sprite reader for all checkpoints, gives these counts. The old reader is still a transfer diagnostic. The phase classifier does not transfer reliably.

| Test | 500 | 1,000 | 1,500 |
|---|---:|---:|---:|
| Long replay, Pac-Man misses of 117 | 3 | 66 | 28 |
| Long replay, Pac-Man within 8 px of real | 27 | 12 | 10 |
| Long replay, named ghost misses of 227 | 61 | 61 | 15 |
| Long replay, named ghost appearance/disappearance count | 38 | 90 | 55 |
| Six short replays, Pac-Man misses of 79 | 27 | 33 | 44 |
| Six short replays, named ghost misses of 79 | 46 | 38 | 24 |
| Six short replays, named ghost appearance/disappearance count | 35 | 69 | 58 |

The 1,500-update factual ghost reader gets 227/227 visible targets in the long replay and 79/79 in the short replays. The factual player reader misses 17/117 long-replay targets at 1,500, against 8/117 at 1,000 and 4/117 at 500. In the short replays it misses 4/79 at both 1,000 and 1,500. Ghost continuity strengthens in these probes. Player visibility and trajectory fidelity behave differently across horizons. The long replay is one seed, and the comparisons are checkpoints along one world-training run.

The first-32-root steering screen additionally fits a shared affine token alignment using 384 paired factual TRAIN images for each checkpoint, keeping the original tracker weights fixed. The tracker reads both factual directions on 27, 27 and 26 of the 32 roots at 500, 1,000 and 1,500. Both generated commands are right on 23/64, 17/64 and 25/64 paired draws. The 1,500-minus-1,000 comparison is +12.5 points, with a paired root-bootstrap interval of [+1.6, +23.4]. The 1,500-minus-500 comparison is +3.1 [−7.8, +12.5]. This supports a rebound in first-step response on this panel. Long-horizon player accuracy remains lower than at update 500.

[1,500-update replay](step1500.json) · [Calibrated steering screen](steering_calibrated.json).

Fresh phase probes trained on the same 3,868 factual TRAIN frames for each checkpoint correctly read 105/117 actual-active frames on the long factual DEV clip at 500, 1,000 and 1,500. On the corresponding dreams they call active on 86, 89 and 45 of those 117 frames. The 1,500 dream has 40 observations read as READY on the full 150-frame horizon, whereas the actual recorded frames comprise 117 active and 33 dying frames. This points to a phase regression in this matched replay after reader refitting. It does not measure exact RESTART performance across a terminal event panel.

[1,000-update phase probe](phase1000.json) · [1,500-update phase probe](phase1500.json).

## World monitors and a 20% eye preview at 1,500

The v4 and continuation checkpoints use the same 2,000-window unweighted v4 monitor. Values below are scaled by 1,000 for G1. The model continued to acquire uniformly at all the recorded checkpoints. Periodic eye fitting took place in shadow.

| Monitor metric | v4 | 250 | 500 | 1,000 | 1,500 |
|---|---:|---:|---:|---:|---:|
| G1, all signal levels | 1.805 | 2.070 | 2.054 | 2.072 | 2.074 |
| G1 at signal 0 | 0.664 | 0.748 | 0.742 | 0.763 | 0.735 |
| G1 at signal 0.875 | 1.482 | 1.815 | 1.838 | 1.747 | 1.956 |
| Periphery effective rank | 6.398 | 6.417 | 6.430 | 6.438 | 6.426 |
| Periphery RMS | 0.02019 | 0.02013 | 0.02006 | 0.01993 | 0.01993 |
| Fine-view RMS | 0.02758 | 0.02790 | 0.02801 | 0.02821 | 0.02802 |

For the deployment preview, version 376's shadow candidate is tested at 20% on the frozen 1,500-update world. Eight active-play DEV starts run 24 dream frames per arm with the same prerecorded keys, warmed state and world sampling seed. The candidate shares the uniform choice on its inactive mixture branch. In this tape it chose another window on 31/192 frames. The standard tracker and named-ghost readouts are shared across both arms, and the obsolete transferred phase readout is excluded from the headline comparison.

| Count | Uniform | 20% learned |
|---|---:|---:|
| Pac-Man misses out of 188 factual visible targets | 72 | 72 |
| Pac-Man positions within 8 px of factual | 18 | 17 |
| Named ghost misses out of 588 factual visible targets | 200 | 207 |
| Named ghost appearances/disappearances | 140 | 142 |
| Gaze window changes out of 184 transitions | 179 | 177 |

These are eight short paired inference replays. They demonstrate the candidate's behavior on the existing frozen checkpoint. A 20% co-adaptation phase would be a separate experiment.

[Paired eye traces](eye_behavior1500.json).

## Reward-head check across the continuation

The same seeded v4 DEV event replay supplies 16 targets per role. The score is whether the modal reward bin from the generated frame matches the actual engine reward bin. All checkpoints use the same initial history, command, and sampler seed for a given target.

| Reward targets correct | v4 | 500 | 1,000 | 1,500 |
|---|---:|---:|---:|---:|
| Ordinary pellet | 15/16 | 15/16 | 15/16 | 15/16 |
| No-score play controls | 13/16 | 15/16 | 14/16 | 14/16 |
| Energizer | 14/16 | 14/16 | 13/16 | 14/16 |
| Fruit capture | 10/16 | 10/16 | 10/16 | 10/16 |

Reward-bin accuracy is broadly stable on these small cohorts. Visual fruit or pellet updates and long-horizon score accuracy are separate outcomes.

[Paired reward traces](reward_checkpoints.json).

## Checkpoint at 2,000 updates

`run/regraded/ckpt_29.pt` is absolute update 9813 and 14,850,048 frames. Its revised gate published version 501 at 20% learned acquisition. The two dedicated game-over lower bounds were −0.008472 on 32 monitor games and −0.009787 on 100 DEV games, against −0.010050. The saved world itself still reflects training under uniform acquisition. The resumed trace records 20% adoption after the save.

The fixed 2,000-window G1 monitor reaches 0.00190081, down 8.3% from 1,500 and up 5.3% from v4. All eight signal levels improve relative to 1,500. The periphery effective rank is 6.3719, close to v4's 6.3984. This is the best global G1 among the continuation saves so far.

On the same first-32-root calibrated steering panel, both commands are right on 29/64 draws, against 25/64 at 1,500 and 12/64 at v4. Both current transfer floors are 26/32 factual roots. The paired 2,000-minus-1,500 interval is [−3.1, +15.6] percentage points. This is the highest observed first-step count so far with the same small panel.

The long uniform-gaze replay deteriorates. The player is missing on 102/117 active visible targets, including a 101-frame gap, and only 6/117 positions are within 8 pixels. The factual player reader misses 13/117 on the same checkpoint, against 17/117 at 1,500, so worse factual visibility cannot explain the larger dream loss. Named-ghost misses rise from 15/227 to 127/227 on that replay. On the six short replays the player misses 45/79 instead of 44/79, lands within 8 pixels on 15 instead of 10, and the ghost misses are 30/79 instead of 24/79. This is a long-horizon concern on the matched seed, with smaller changes on the six short starts.

The 40 training updates on either side of the promotion give 38,888/39,708 successive fixation changes before and 38,520/39,617 after. The mean jump drops from 3.61 cells to 3.51. This is a descriptive comparison of adjacent streamed histories.

A fresh TRAIN-only phase readout gets 105/117 of the actual active frames when given the corresponding real observations, matching the earlier checkpoint probes. In the dream it calls only 41/117 of those frames active, versus 45/117 at 1,500 and 86/117 at 500. This is one long replay. The 2,000-update checkpoint still has phase errors on it after a fresh readout.

[Official eye qualification](../20261207_ap1p4_finetune/run/regraded/eye_qualification.jsonl) · [Paired steering](steering_calibrated_2000.json) · [Actor replay](step2000.json) · [Fresh phase probe](phase2000.json).

The separate frozen test of published version 501 pairs eight 24-frame dreams under uniform and 20% learned gaze, with the same starting state, command tape and sampler draws. On 188 visible-player targets the two arms miss 61 and 70 and locate 32 and 29 within eight pixels. On 588 named-ghost targets they miss 237 and 244. Gaze moves on 179/184 and 178/184 successive frame transitions. This small panel supplies no gameplay gain for the eye at the published rung. It precedes world training under learned acquisition and is separate from the forecast safety qualification.

[Frozen published-eye replay](eye_behavior2000.json).
