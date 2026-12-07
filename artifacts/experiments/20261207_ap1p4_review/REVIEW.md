# AP1-P4 fine-tune review

Reviewed caa74786, 03d3ebf0 and 5cf244f7. The fine-tune and demo source trees were left as reviewed. This directory holds isolated checks and a display prototype.

## Fine-tune contract

- The action-null stream dropout, sensitivity normalization, 0.1 floor and periphery weighting agree with the measured soft v2 pilot. The port supplies the v4 capped record to both CAER teacher passes and the student, and keeps the clean record for Mamba. Both worlds use the same unweighted v4 monitor contract. The previously observed steering improvement is on v2.
- A zero world learning rate freezes parameters, while the unconditional AdamW step still changes optimizer state. After 150 shadow updates, the multipliers on the source first and second moments are 1.37e-7 and 0.861. Those moments acquire warm-up gradients and the streams advance. Exporting a frozen-checkpoint eye and seeding the controller before the first world update would continue the source optimizer and streams from their actual checkpoint. Handoff should reset trace pointers and keep the eye in shadow through the steering check.
- The absolute checkpoint grid places checkpoints 26 and 35 at relative updates 498 and 4,998. Two nominal final updates fall after the final saved model. The exact run-relative budget should also be reflected in the checkpoint naming and resume contract.
- The first evaluator runs after the first checkpoint's training and before its write. The world represented by that checkpoint used uniform acquisition, even if its metadata already contains a new published eye. A first publication at the final checkpoint can provide a head while leaving the saved world trained under uniform acquisition.
- The real shadow fit evaluates reward and visual at all 49 locations. The earlier 49-reward/four-visual Pac-Man fit used a distinct bootstrap budget. The smoke shortens the bootstrap and forces a rung when the evidence fails, so it exercises the paths without showing that the actual v4 eye can meet the release gate.

## Release and runtime

The fixed release tape has 256 sites from 25 independent games drawn from a pool of 32. Its changed-reward cohort has 140 sites, including 66 ordinary +10 rewards. There are 19 fruit-capture targets, two exact restarts and zero game-over targets in the entire tape. It measures one final-fixation intervention after shared uniform factual history. For active acquisition, qualify the actual mixture on separately acquired histories, check ordinary reward and continuation, and use self-fed steering and lifecycle guards. The controller retains the fitted candidate until its first publication. Under a failed gate, the current configuration retests that candidate as the world changes. The release evidence for an active policy should refer to the exact checkpointed head and world.

The frozen-v4 preflight ran 150 real shadow-stream chunks, fit 608 sites with 49 looks and 700 head steps, and applied the unforced production evaluator. The visual gain was +0.000188 nats with a lower bound of +0.0000865. The changed-reward mean was +0.002969 nats with a lower bound of −0.000551. The visual condition passed and the changed-reward condition failed. The checkpoint-specific head remains at rung zero and served version zero. This result concerns the frozen parent. Its fate after a world update remains an empirical question.

The native sample has a callback between the finished coarse/lighting draw and the glimpse draw. The prototype consumes the actual chosen coordinates there and commits that same fixation for the temporal context and belief. The uniform version records the existing choice. In a native-session comparison, eight fixed-command CPU frames matched exactly on periphery, reward, terminal decision, capped record and world random state. A 16-frame v4 run through the original remake produced a recorded green 3×3 observation-window outline over the actual display. The prototype can load matching published checkpoint weights or visibly log that it is running a separate shadow preview.

[Contracts](run/contracts.json) · [Frozen shadow gate](run/shadow/preflight.json) · [Uniform parity](run/outline_parity.json) · [Prototype](look_overlay.py) · [Rendered frame](run/outline_preview.png).

## READY support

The v4 physical TRAIN store contains 3,141 intact death-to-READY clocks. Its emitted schedule replays 20,123 of them against 27,813 in v2. In a rough constant-budget replacement calculation, a 96-frame window with one intact clock would need 6.8% of the observations to restore v2's emitted density. A 112-frame window also covering the return to play has 3,058 qualifying anchors from 1,525 parents. The same calculation gives 8.2%. Those 112-frame windows are 28.2% active play against 69.6% in the ordinary schedule. Replacing that much ordinary data would also change motion and pellet exposure. This is a bound based on occurrence per window, pending an exact loader-schedule audit for any experimental mixture.

On the same frozen v4 weights, the previous 96-frame READY replays still draw READY on time in 2/48 samples when the cap is removed both from the current record read alone and from the full warm history and current read. The eight-frames-early control stays at 1/48, and the factual reader gets both boundaries right on all 24 roots. This tests the inference record route while keeping the same trained model. Data coverage and the effect of the cap during training remain competing explanations for the original regression.

Keep the primary CAER stage on the v4 data stream to test steering. If a demo-length replay repeatedly fails to resume after a death, a short matched continuation can compare ordinary replay against a small fraction of intact death-to-resume histories. Score the actual clock, premature transitions, steering, release and ghost persistence on independent games.

[Support census](run/support.json) · [Same-weights cap swap](run/ready_cap.json).

## Current-look intervention in the demo

The core sampler draws the current periphery and lighting before the eye choice. The current demo world then gives the realized fine glimpse to the reward/termination outcome path. Decision 2 specifies that the current outcome precedes the look. On 12 frozen v4 DEV roots across pellet, fruit capture and game over, four forced looks with identical history, key and random state yield exactly the same periphery. They change the reward distribution slightly. Median maximum within-root total variation is 0.00085 and the largest is 0.02350. The largest conditional termination-probability range is 0.00026. The sampled rewards, most likely reward bins and sampled terminations agree in all 12 tested roots. The dependency is measurable; this small screen supplies no evidence that it changes actual demo outcomes. A learned-eye rollout still needs a behavioral guard with its own acquired history.

The 16-frame learned preview drives the remake from the frozen v4 model and the fitted shadow candidate at an 80% mixture. It is a wiring check and the candidate has rung zero on the real release gate.

[Current-look intervention](run/outcome_gaze_summary.json) · [Uniform preview](run/uniform_outline.mp4) · [Shadow preview](run/shadow_outline.mp4).

The five committed CUDA parity tests passed on rerun. The committed smoke's forced promotion remains a plumbing check. The unforced frozen preflight is the separate qualification result. No fine-tune was launched.
