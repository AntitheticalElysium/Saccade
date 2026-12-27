# AW1 investigation

**One completed fit.** The second initialization was stopped on request at update 62 and excluded throughout. Nothing is queued. These results compare the eight policies that shared one predictor, with four primary actors tested in live play. They quantify uncertainty over games, not across training seeds. [Compute boundary](REPLICATION.md#final-compute-boundary-27-december)

![One completed fit, recorded decisions and real games](decision.png)

**Recommendation.** Keep the original policy as a reference. Dividing one stack into four layers before and four after the look is the simpler candidate. It matched the observed return at lower motor cost. The confidence interval still allows a moderate loss. Carrying state through two full passes with a shortcut from the first decision performed worse. The motor message demonstrably steered fixation, with no clear return gain. Keep the link experimental.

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

## First fit

The first fit, `main4`, finished all 1,250 updates and 1.28M additional observations. Each of the eight policies received 423,663 voluntary commands. One fresh process verified the full state at the end, including all actor optimizers. The evaluation export matched each restored policy, the world and the eye. The shadow candidate reached v6333 on 101,920 sites. It had no new release opportunity in this half-interval, so the official baseline remains uniform. Median update 6.79 s for the entire matched group. Peak allocation 3.96 GiB. The [interruption at initial sizing](#admission-to-the-matched-fit) was outside this fit. [Run timeline](main4_training.json) · [Export identities](main4_verified.json) · [Verification](verify_export.py)

### First fit on unseen actions

On 47,112 voluntary decisions in 144 persistent DEV worlds, carry cost 0.0164 [0.0126, 0.0201] nats over the two fresh states with the same early shortcut. Dividing a single stack into two halves saved 0.0101 [0.0059, 0.0142] against doing all the work at the end. Each compares the same depth and the same final rule. Their signs differ. [Decisions](main4_144_8_decisions.json)

| Layout | Log loss | Exact sampled action | Milliseconds¹ |
|---|---:|---:|---:|
| Two fresh states packed together | 1.3448 | 55.60% | 63 |
| Carry, 8 + 8 with early shortcut | 1.3611 | 55.26% | 101 |
| Split, 4 + 4 | 1.3536 | 55.36% | 55 |
| After only | 1.3637 | 55.12% | 55 |
| Two fresh states, separate calls | 1.3501 | 55.49% | 101 |
| Carry, 8 + 8 with direct final read | 1.3443 | 55.55% | 101 |
| Split with early shortcut | 1.3946 | 54.67% | 55 |
| Before only | 1.3550 | 55.37% | 56 |

¹ [Forward and backward](main4_timing.json) on one 64-observation sequence of a fixed world. The shared world and instructor are outside this clock. The table covers one complete initialization.

I added a [simultaneous check](comparisons.py) after seeing the imitation results. The common 95% band uses the largest absolute standardized bootstrap shift over all 28 policy pairs, within each metric. Direct carry versus the packed control was −0.00044 [−0.00618, +0.00530] nats. Removing the shortcut on the carried state saved 0.01679 [0.01168, 0.02191]. Split and before-only differed by just 0.0014, unresolved. So the benefit over waiting for the crop could come from early processing even if the crop adds little. [All contrasts](main4_decide_allpairs_144.json)

On the live sensor forks the movement head retained [1,152/1,152](../20261227_ap1_shared/motion_cuda_main4_10.json). The motor does use memory directly in recorded play. Removing its access cost the split controller 0.1331 nats overall. On the 2,012 demonstrations whose teacher's preferred command changed after truncating history, it cost 0.3256 nats and 1.39 accuracy points. These states are difficult. The controller matched only 28.3% of actual actions in that subset with full access. Having a helpful direct memory does not establish that the information used was old.

### What the second pass receives

The first held-out fit shows a distinction between dependence and architectural preference. In the 48-world replay, replace the carried state with a fresh post-look start **while preserving the original contribution of the preliminary decision to the classifier**. The actual 8 + 8 policy loses 0.110 [0.092, 0.129] nats. The split policy loses 0.492 [0.436, 0.551]. So a model given this path uses it. It might still be matched by a different model allowed to learn another computation.

Keeping the first vector and restarting the other seven instead costs the split policy 0.0067 [0.0037, 0.0098] nats. Restarting just the first costs 0.489 [0.431, 0.550]. Forcing all 32 requests in the same bank at a layer to share a mixture costs 0.0158 [0.0063, 0.0265]. Forcing only the best real encounter, preserving the probability of one, costs 0.0093 [0.0036, 0.0147]. But blocking feedback into later questions gives an unresolved +0.00087 [−0.00158, +0.00368]. There are independent uses for multiple questions even if much of the state that must survive a fixation is summarized in one vector. [All first-fit interventions](main4_routes_48.json) · [Controls](HANDOFF.md)

### A different test of usefulness

On 474 held-out moments, all 49 windows were compared at both ordinary and degraded resolution. A scorer with the actual first provisional token improves demonstration log score by 0.00204 [−0.00079, 0.00501] nats over the same scorer with another episode's token. Compared with the predictor using the prior belief, the change is +0.00025 [−0.00206, 0.00263]. Neither is conclusive. Even the best location chosen in hindsight gains 0.0388 over uniform while the high-resolution part at that choice contributes just 0.0012 [−0.0010, 0.0030]. A low-resolution crop still communicates its location and the scene there. These numbers do not separate those two signals. The eight-vector alternative, the action distribution, and belief plus the first vector did not resolve a matching-message benefit either. [Look intervention](main4_512_256_gaze.json) · [Multiple messages](main4_extra_messages.json)

On the repeated forecast panel the further-trained world saved 0.00063 [0.00027, 0.00099] nats of late reward loss versus the completed AP1. The change in continuation loss was +0.00003 [−0.00006, 0.00013]. This further training used normal world losses independent of the actor gradients. [Drift](main4_drift_outcomes.json)

### Sharp detail versus the availability of a second computation

On the same 474 held-out single-life moments, replacing each current sharp observation with the degraded view at the same address changed the preferred command in 0.46% of cases for the packed policy, 0.61% for carry, 0.43% for split and 0.44% for after only. Rates are expectations across 49 choices at one moment. The complete before-only control was invariant. No reliable demonstration log likelihood benefit of full detail emerged for any of the four primary policies. For carry the change was −0.00024 [−0.00086, +0.00039] nats. Two independently chosen sharp locations yielded different commands at 1.91% on that policy. Compare that with the 17.14% of changes between provisional and final choices in the separate, persistent-world exam. Such a revision can come from further computation or an updated belief even when the choice of detail carries little weight. The samples differ. Do not subtract these percentages. [Crossing belief with the visual path](main4_acuity_256.json)

The original crop scores were reproduced exactly on replay. Two different mixed-precision batch layouts had maximum logit discrepancy 0.0625. The resulting change in the estimated value of sharpness on carry was −0.000014 [−0.000070, +0.000042] nats. The main log score conclusion does not depend on treating near-tied argmax choices as hard evidence.

**Live precision check.** I excluded the fine-only shortcut after [a trained preflight failure](REPLICATION.md#precision-and-live-sizing). Across all eight deployed variants, sixteen held-out streams and 72 observations each, pre-look proposals, policy logits, temporal keys, cached tensors and stored hidden features then matched the full recomputation exactly in the original layout. This covers 9,216 policy steps, with the actual commands forced in order to compare states. [Verified result](main4_live_verification.json)

### What the older scores represent

I reproduced the [earlier recorded actions](HISTORY.md) in the current simulator on all 320 older starting maps under each original environment tape. Each observed reward, end, achievement, tool opportunity and tool outcome matched. The three-fit ensemble's discounted 10.724 is 12.605 undiscounted. The first 320 games of the one-token revision study score 4.907 discounted and 5.603 undiscounted. They can serve as separate references on those tapes. Their amounts cannot be subtracted directly from the current 256-start test. [Original tapes reconstructed](archived_controls.json)

### First 256 actual starts

The recorded demonstration panel alone did not tell us which policies would play well. The following are mean undiscounted rewards through first death or 256 actions, with paired 95% intervals for the differences. Use the [256 independent starts](main4_matched_256_live.json). Each candidate sampled actions from its own distribution. Every first-fit baseline used the official uniform fixation fallback.

| Main policy | Reward | Made a wooden pickaxe | Made a stone pickaxe |
|---|---:|---:|---:|
| Two fresh states packed | 9.65 | 214/256 | 57/256 |
| Carried with early shortcut | 8.92 | 188/256 | 35/256 |
| Split | 9.68 | 210/256 | 61/256 |
| After only | 9.59 | 217/256 | 78/256 |

Carry versus packed was −0.736 [−1.252, −0.221], split versus after-only +0.096 [−0.382, +0.604] and split versus packed +0.030 [−0.495, +0.554]. The split player achieved much the same observed mean in about half the *motor* computation of two full separate calls. The packed control is already cheaper to train than two separate calls. The gap to the instructor is substantial. Uniform random actions earned 1.52 and the instructor at 25%, 10% and zero random substitutions earned 12.92, 16.33 and 18.29 on the same starts. The instructor has symbolic input. No learned policy here collected a diamond. [Task outcomes](main4_achievements_256.json) · [Symbolic policy](teacher_summary_256.json)

In this first fit, the most distinct shortfalls of carry compared with packed were stone collection (−14.1 points) and making a stone sword (−13.7). It earned the waking achievement 15.6 points more often. The descriptive 95% band across all 22 achievement differences has a radius of 10.9 points. These are descriptive differences within a single fit.

### The signal reaches the eye

Same 256 starts, same trained carried motor, same environment and action noise. These follow-up gaze selectors were fit to the frozen motor's 49-location responses on other games. The choices were made prospectively on each agent's actual trajectory. There is no goal label, simulator consequence or information from the actual patch available when choosing.

| Fixation rule | Mean return |
|---|---:|
| Official uniform fallback | 8.92 |
| Learned from pre-look visual features | 9.04 |
| Same with prior belief | 8.94 |
| Same with provisional motor state | 8.67 |
| Same intention selector with another game's signal | 9.06 |
| Unserved predictive candidate at the end of AW1 | 8.97 |

The relevant motor cue changed 88.5% of the sampled locations relative to the exchanged cue, using the same uniform draw at eligible moments on the exchange histories. The effect is not simply an artifact of how the sampler orders its choices. On the recorded panel, the corresponding first readout seed produced a mean total variation distance of 0.743 and a different most likely location on 87.3% of trials. Information changes the decision to look. No clear improvement in play followed. Return with the real motor message against the belief cue was −0.27 [−0.77, +0.22]. Against that exact same selector fed the exchanged message it was −0.39 [−0.85, +0.06], grouping games in their 128 exchange pairs. The shadow predictor versus uniform was +0.05 [−0.36, +0.45]. [Gaze](main4_feedback_256_live.json) · [Signal intervention](main4_exchange_256.json)
