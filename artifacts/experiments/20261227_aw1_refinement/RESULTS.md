# AW1 investigation

Implementation and coverage evidence are separate from learning. The matched continuation can start only after the new parent finishes its own evaluation. The [plan](PLAN.md) and [judgement](MEASURE.md) specify which comparisons identify the mechanism.

## Before the parent completes

- Across 45,056 recorded observations, the stream and the labels matched independent replays, including a fresh reload of the stream and transitions between 64 and 256 steps. There were 30,150 available labels and 15,181 in the eight watched streams. Every sensor array remained identical. [Replay](stream_check.json)
- The four policies each have 9,425,105 parameters. A four-step CPU test on one real stream using fresh test weights established useful gradients and exact restoration of private temporal and optimizer state, with the rest of the model unchanged. Neither those weights nor their results choose the trained controller. [CPU fixture](dry_0.json)
- With a deliberately sensitive test readout I recomputed 49 real crops, each also at reduced resolution, including a later moment after prior evidence became accessible. The original factual movement logits replayed within 0.00000030. The common-batch pre-look state was invariant to the choice. [Causal test](sweep_test_0.json)
- Updating just the new nine fine slots in streaming inference agreed with a second literal pass on the same state and noise. The carried controller went through 70 steps including one refresh. The incoming command, outgoing command and displacement matched the recorded stream exactly. [Recorded-play test](playback_0.json)
- The fresh-game simulator reproduced the original renders, rewards, terminations and sensed displacement on 16 held-out tapes for 35 steps. It also ran a uniform action reference on four groups of 16 fresh starts. [Simulator calibration](classic_fixture_16.json)
- [The original collector](../20261222_persistent_corpus/collect.py) samples commands from the expert. Of 268,035 eligible awake demonstrations in the persistent DEV trajectories, 50,176 differ from the expert's most likely command. The expected count under the teacher distribution was 49,906. The checked 24-world panel contains 7,968 actual demonstrations and 334 opportunities where truncating the instructor’s history changes the favorite action. These distinctions motivated the separate log loss, probability and accuracy reports. [Census](opportunities.json)
- In the exploratory window scorer's first synthetic check the lower bound was +0.194 versus the +0.20 target. This used 52 test rows and six training epochs. The revised fixture uses the intended 24 epochs and a separate 256 rows. More importantly, it forms independent pairs of **episodes** before swapping cues and resamples those pairs. The resulting lower bound was +0.395. The identical-policy contrast was exactly zero. No real agent was tested by that fixture. [Positive and negative controls](known_answer.json)

This is preflight evidence. No result from a parent younger than the full run licenses an inference about AW1.

## Recheck on the first real snapshot

I loaded the atomic state and the evaluation snapshot at 2.56M on CPU. Weights matched. The optimizer, carried state, streams, record, historical store, random state and both eye heads restored exactly. The handoff created a private empty trace with the same predictor, candidate, published version 396, scale and fitted state. Generating the next 1,024 observations with the separate teacher lookup reproduced all sensor fields and returned 677 voluntary labels. No parent state was changed. [Parent checks](parent_1.json)

The four disposable policies each retained gradients to both the final correction and the projection that reads earlier moments. On step four the four memory projection gradient norms ranged from 0.0387 to 0.0450. Using independent mixed-precision scopes prevents the temporary, untrained offer in the first pass from affecting the gradient in the next. This CPU check establishes connectivity. It doesn't test mixed-precision GPU behavior. [Gradients](dry_1.json)

The two natural locations reproduced their factual movement logits to within 0.000048 while sweeping windows. An independent single-step replay matched its complete recomputation of action logits within 0.000001. I checked the carried policy through a refresh at 64 steps. Incoming and outgoing commands and motion in the stored fields matched exactly. These tests needed nonzero policy readouts for sensitivity. They do not tell us which, if any, is the best trained policy. [Crop sweep](sweep_test_1.json) · [Streaming](playback_1.json)

The [expanded rehearsal](dry_2_expanded.json) also covered two separate calls to the parallel policy, a carried state with a direct classifier, a split stack with a decision shortcut, and a before-only action. All have separate policy and optimizer state. These diagnostics are pretraining checks. The [live reference](classic_fixture_16.json) now includes all 16 batches of 16 starts.

## Checking what passes between the two decisions

A separate [test of the handoff](HANDOFF.md) preserves the activated early state used by the classifier while substituting fresh seeds in the second pass. With a disposable policy it reproduced the main examiner exactly for all four actors. Replaying queries from the empty-memory pass had **zero** effect before the connections from the query's state were opened. After giving those projections nonzero values, the same intervention moved the maximum action logit by 0.043 to 0.054 across the four actors. The cast to dense scores alone had an effect below 0.0009. [Numerical controls](handoff_fixture.json)

For the [sensory pathways](EVIDENCE.md) the independent CPU replay agreed with the carried motor's original sharp and degraded sweeps to within 0.00000036 on two test frames. With nonzero sensitivity readouts, all four controllers responded to both of the possible paths from the crop. The before-only policy remained exactly invariant to both paths, across all 49 alternatives. [Two-path tests](acuity_fixture.json)

## The real parent

[Checkpoint 10](parent_10.json) passed the CPU restore. Its 727 rows of retained store state, optimizer, seven pinned kernel settings, sensors, both eye states and the exact 25.6M-step fixation trace were checked before giving an expert target to any model. The first 1,024 observations of the proposed continuation had 622 eligible commands on all streams. The policy training mask will take only the predeclared eight streams. Sensor arrays with and without the separate annotation lookup agreed exactly. The qualified version is zero and shadow candidate 6021 is preserved.

## Admission to the matched fit

The first private allocation (two microbatches of eight streams, all eight policy variants) exceeded the GPU allocation cap on the third world backward. No update from that trial entered the study. Repeating from the exact finished AP1 with four microbatches of four streams preserved the 16-stream update, eight observed streams and exposure. Both attempts consumed 311 and then 373 valid expert commands during the first two updates. The surviving trial had 1,380 voluntary labels per policy after four updates. A separate process restored the learner, including the private policy histories, weights, eight optimizers, common world, eye, stream and random states. The eye had advanced to 96,944 labels and v6022 in shadow. The parent stayed at 96,928 and v6021. No mixed readout or data from the failed trial was carried forward.

## Matched references for the trained policies

Before reading any play scores I verified the original symbolic teacher against all 24 slots of each of the first four archived batches, through death or 96 steps. Every one of 8,764 commands, rewards and terminations matched the original collector. On the 256 independent starting states the stripped-down simulator also exactly reproduced the earlier random-policy summaries, within 0.000001 reward. The same starts serve for the zero, 10% and 25% exogenous-action references. The teacher sees symbolic input. The player has only its normal inputs. [Reference](teacher_256.json)

[Forecast handoff](fixture_drift_outcomes.json) on two paired comparisons had the expected zero difference from the completed AP1. [Live memory fixture](deny_fixture.json) let a disposable policy depend on memory with all incoming observations, aims and commands forced identical. The direct motor switch changed action logits and left the posterior identical. Withholding all store addresses across the three paths also moved the posterior after the first 64-step refresh. Recent-only and equally thinned motor memories agreed with ordinary inference through step 65. My first logging attempt indexed the test policy's logits twice and stopped on the first step. The corrected fixture reads the returned logit vector directly.
