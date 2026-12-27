# A motor-free shared memory world

**Training completed.** The 16:06:55 UTC launch on 26 December reached 25.6M observations with the tenth monitor at 06:27:57 UTC on the 27th. This is a single isolated Craftax experiment. The canonical package, December pilot and its continuations stay unchanged. Use [the preflight](PREFLIGHT.md) for the design and assumptions.

## Completed AP1

- 15,625 optimizer updates from scratch. No motor or expert targets in those updates. All ten release tests and monitors completed. No restart. The complete parent is [ckpt_10.pt](../../saccade_ap1_shared_craftax/p1_world1/ckpt_10.pt). It and latest.pt are the same file. Only the final numbered checkpoint is fully resumable. [Recovery checks](../20261227_aw1_refinement/parent_10.json)
- **14 h 21 min 3 s total**, including about 12 h 48 min of active updates, 23 min of eye tests and 69 min for monitoring, writes, startup and the remaining costs. The total is measured. Active time extrapolates from complete groups of updates away from the release boundaries. The 256-step updates averaged 8.03 s, with peak allocation 3.86 GiB. This is 21 minutes over the 14-hour target. [Accounting](wall.json) · [Optimization follow-up](../20261227_monitor_cost/PLAN.md)
- The final denoising monitor was 0.001628 against 0.001601 on AP1.5, 1.71% higher. Single-life loss was 0.001522 versus 0.001490 and persistent-world loss was 0.001734 versus 0.001711. All are within-model latent errors. Compare the controlled physical reconstructions and outcome forecasts separately.
- **The eye learned and was withdrawn.** Both the new and previous models logged 24,780 head updates and the same time-weighted 40% mixture of learned looks. Those looks came at different times. The new world used an 80% mixture in intervals 2–6 and a uniform policy in the rest. The last candidate, v6021, gained 0.0220 on changed rewards and 0.0662 on death, but scored −0.00063 [−0.00157, +0.00020] on ordinary vision against uniform. The guard returned inconclusive. The official fallback at the end is uniform. The later policy experiments keep that fact explicit. [Full trace](training_summary.json) · [Coverage definition](ATTENTION.md)

## What the final parent forecasts

On identical histories of 144 persistent DEV worlds, with the same uniform looks and all real commands, both outcome measures improved. The comparison is across one seed per recipe. Confidence intervals below resample 72 pairs of worlds. They describe uncertainty over these games. They cannot estimate how much another training seed would vary.

| Loss, nats per transition | AP1.5 | New AP1 | Saving [95% interval] |
|---|---:|---:|---:|
| Reward, all 362,880 actions | 0.103384 | 0.101022 | 0.002362 [0.001183, 0.003647] |
| Reward, 181,224 late actions | 0.101349 | 0.096972 | 0.004377 [0.002837, 0.006026] |
| Reward, late and awake | 0.107507 | 0.103462 | 0.004044 [0.002331, 0.005915] |
| Reward, late and asleep | 0.075886 | 0.070132 | 0.005754 [0.003086, 0.008624] |
| Continuation given reward, late | 0.003846 | 0.003539 | 0.000307 [0.000112, 0.000511] |

In the new model a plausible but unrelated history costs 0.02171 nats late [0.01702, 0.02701]. This is worse than removing all direct Mamba retrieval (0.01625) and worse than restricting the reader to this life (0.00949). AP1.5's unrelated-history penalty is 0.00019 [−0.00005, 0.00047]. In the new model the swap penalty is now larger while awake (0.02388) than asleep (0.01274). The trained model can depend strongly on its own evidence while an individual task remains imperfect. For example, on unpaid repeat wakings, the new loss of 0.668 is actually above AP1.5's 0.651 and the paired difference is unresolved. [Complete outcomes](outcomes_10_old_10.json)

![When the correct history matters](trajectory.png)

**Which world is it?** Replace the real prior records with another world's, matching the player noise, crossing the uncommon rules and excluding the ordinary damage setting. On 458 clean attacks, using the history with the matching damage law instead of the rival's improved the log score by 0.891 nats [0.405, 1.364]. All 16 independent quartets favored the correct rule. AP1.5 improved by 0.0069 [0.0006, 0.0169]. The new advantage also holds among the 297 attacks in ten quartets that compare 3, 4 and 5 alone, with a gain of 0.386 [0.132, 0.753] nats. No equally convincing transfer appeared for fatigue. The comparisons do not show that an agent can itself choose another goal or recall any arbitrary detail. [Direct comparison](resolution_10.json) · [Fatigue and exclusions](specific_new_10.json) · [Definitions](DAMAGE.md)

![Acquisition at different training ages](sight.png)

## What counts

The parent must complete its 25.6M observations, ten eye decisions, ten monitor readings and a full recovery point with its original random streams. No command is graded by a teacher during AP1. A change in the training monitor cannot say whether the agent retrieved the right memory. The [evaluation](EVALUATION.md) compares those questions on real histories. [Field checks](DECOMPOSE.md) distinguish the available earlier evidence from how it is used.

## Calibration

On four fixed pairs of held-out worlds, I checked the numerical CPU recurrence and the rebuild of the memory answer against the existing GPU evaluations of both 5,000-update models. The absolute discrepancy of the late mean under the own-past condition was 0.000043 nats on AP1.5 and 0.000095 nats on the shared prototype. For the latter, the contrasts to foreign and empty memory differed from their native references by 0.000112 and 0.000101 nats. Use these checks to gauge small contrasts, especially those near zero. They are not a worst-case bound for a new world. The analytic reconstruction is also checked separately against an end-to-end CPU replay in every world. [Calibration data](calibration.json)

For the older **finished** AP1.5 model, the paired CPU reconstruction across 144 persistent DEV worlds gives a late reward negative log likelihood of 0.10135. Denying its history entirely costs 0.00424 [0.00273, 0.00578], while another world's history costs 0.00019 [−0.00006, 0.00047]. That distinction is why the actual past, a plausible substitute, and silence are all needed.

## Run outputs

The [report on compute and depth](../20261226_query_speed/RESULTS.md) and [motor and gaze study](../20261226_motor_and_eye/RESULTS.md) concern the 25 December pilots. The [new action study](../20261227_aw1_refinement/PLAN.md) can only use the completed parent. It never changes this directory's inputs.

## The first checkpoint

The first 2.56M observations used the original uniform tape. The candidate trained on 6,928 sites, version 396, passed the existing release at its first attempt. Relative to uniform it gained 0.03089 [0.02563, 0.03624] on visual log score and 0.07634 [0.03082, 0.12290] on terminations. Its ordinary continuation score fell 0.00069, within the 0.01005 allowance. On the first 40,960 observations after release, 40,841 fixation propensities differed from uniform by more than 0.000001. The 80% mixture was really in use. [Recovery point and stream verification](../20261227_aw1_refinement/parent_1.json)

**A slower visual start.** The held-out monitor was 0.003771 against 0.003317 on AP1.5 and 0.003369 on the shared pilot at the same age. After seeing this, I drew a separate 32-episode monitor sample. Three targets in each of the first 64 observations, all eight noise levels, and a common CPU reference for each pair. Masking place answers throughout the new prediction pass keeps the same visual evidence, Mamba and earlier recorded history. These short observations occur before Mamba can consult another block. The decomposition uses the same full denominator for all components and is checked against the actual per-level loss.

| Contribution to the new minus AP1.5 loss, millionths | Normal | Spatial answers denied |
|---|---:|---:|
| Periphery | +244.2 | +322.1 |
| Fine crop | +232.5 | +239.6 |
| Light | +1.5 | +1.2 |
| Total | +478.3 [410.3, 546.4] | +562.9 [485.6, 648.7] |

Both image channels contribute. The gap is larger at high signal, +697 millionths on the two least noisy levels, against +292 at pure noise. The young spatial read **narrows** the total gap within this test. Neither simultaneous testing of several changes nor this diagnostic can identify a single training cause. The result also exists on CPU without the new CUDA kernels active at inference. [Implementation](levels.py) · [AP1.5 comparison](levels_new_old_1_32.json) · [Prototype comparison](levels_new_pilot_1_32.json)

**First outcome signal.** Late in 144 persistent worlds the true past forecast loss was 0.212166 nats, versus 0.212389 on AP1.5, unresolved. Giving this world a different history cost 0.001304 [0.000664, 0.002061]. 92.5% of that aggregate came from sleep. The first checkpoint is just *before* the consequence and prediction-error channels join. A useful difference between real and foreign histories can already be computed from the other channels. There is no reliable first-checkpoint effect of masking just the new command field.

Correction to my own analysis. The initial action check looked up the field at the unpadded observation index. It failed before reporting any field results on the new model. I corrected it to use the eight leading storage positions and strengthened it to check the entire set of settled entries. Every one of the 60,480 real transitions across the 24 diagnostic worlds had exactly its recorded outgoing action, with no extra settled rows. This affected the separate diagnostic only. [Reward and continuation](outcomes_1_old_1.json) · [Joint prototype](outcomes_1_pilot_1.json) · [Field interventions](demand_new_1_24.json)

## At 5.12M observations

On the full held-out denoising monitor the earlier 13.7% excess over the previous recipe fell to 0.30%. The loss was 0.002148 against 0.002141 for AP1.5. The 25 December joint pilot was still better at 0.002005. The first two stages of the new parent averaged 1.375 and 1.664 seconds per 64-step update away from monitors, against 1.512 and 1.586 for AP1.5 and 2.724 and 2.740 for the original joint pilot. Only the direct engineering replays isolate speed from dropping the motor.

The second candidate (version 1021) scored +0.05560 on vision, +0.03496 on changed reward and +0.04318 on termination relative to uniform. All three improved against the incumbent. It passed the original test. What had **actually collected** that interval's experience was version 396, released at the first checkpoint. That older mixture put a zombie inside the sharp crop on 10.2% of 744,504 awake observations containing one geometrically. The exact opportunity at uniform was 16.6%. With those same fixation preferences applied independently of which image was shown, it was 11.8%. The eye touched the HUD 47.7% of all observations versus 28.6% at uniform. This eye could pass the prediction test before it learned to look at visual threats. [Measured exposure](attention_new_2.json) · [Census protocol](ATTENTION.md)

**Lagging reward forecasts.** On the 144 worlds' uniform recorded histories the new world lost 0.17954 nats late in the game, against 0.17378 for AP1.5 and 0.17090 for the joint prototype. It assigned more probability to unchanged rewards, losing less on the many zero-reward steps, and paid for it when something happened. Swapping the past cost 0.00189 [0.00126, 0.00264] against 0.00005 for AP1.5. Almost all of the swap penalty still came during sleep. The awake penalty, 0.00014 [−0.00003, +0.00030], was unresolved. Greater use of memory and a better prediction are separate tests. [Earlier recipe](outcomes_2_old_2.json) · [Same-age pilot](outcomes_2_pilot_2.json)

**One specific event really comes back.** On the same 24 worlds as at 2.56M, the first Mamba head's top result was the earlier paid wake of the current life on 150 of 196 repeat awakenings, up from 29. Its median effective support conditional on giving an answer was roughly 615 observations in late awake play, 2.2 on those repeats. Withholding just the stored belief hurt those repeats by 0.0689 nats [0.0344, 0.1128]. It also made the first reward of a new life easier to predict. Forcing each question to pick exactly one winner cost 0.188 [0.019, 0.335] nats on the 98 eligible first cases. There was mixed evidence on the settled outgoing command, with a small benefit on repeats, a penalty on first cases and no dependable effect over the late panel. One seed and exploratory subgroups. [Results](demand_new_2_24.json) · [Available fields](DECOMPOSE.md)

### The 5.12M gap is not just a bias toward zero

The nonzero-reward rate late in these worlds was 5.42%. The new forecast averaged 4.79%, the previous recipe 5.71%. Anticipating too few events was real. A second defect was in identifying when the events would happen. For negative rewards, average precision was 0.192 for the new parent, 0.314 for AP1.5 and 0.323 for the joint pilot. This compares all agents on the same **uniform** fixation histories. It does not establish why training created the difference.

| Late reward excess loss over AP1.5, nats | Estimate | Paired interval |
|---|---:|---:|
| Event or no event | 0.00335 | 0.00213 to 0.00459 |
| Remaining loss for amount and sign, averaged over all steps | 0.00241 | 0.00189 to 0.00297 |
| Total | 0.00576 | 0.00437 to 0.00717 |
| Total after each agent's event odds are recalibrated on other maps | 0.00532 | 0.00413 to 0.00652 |

The bin decomposition is exact up to numerical precision. The diagnostic calibration fit takes away about 8% of the excess. This does not call for a deployed correction. [Question](CALIBRATION.md) · [All estimates](odds_2.json) · [How the test is being extended to active histories](CONTROLLED_VISION.md)

### When the eye makes a difference

In 32 persistent DEV worlds, 793 distinct moments and 49 possible looks at two resolutions per moment, I replayed two histories. The old visual observations were identical. One version allowed Mamba to retrieve earlier moments, the other removed that route at every step since reset. All decisions used the second checkpoint's deployed head. The test isolates how access to memory influences gaze through the incoming belief. It covers only a single subsequent forecast.

| Sampling rule | Sites | Gain from the chosen distribution over uniform, nats | Gain of real detail over degraded evidence at the same locations |
|---|---:|---:|---:|
| Random | 256 | −0.0013 [−0.0072, 0.0039] | +0.0022 [−0.0011, 0.0079] |
| Changed reward | 256 | +0.0234 [−0.0002, 0.0490] | +0.0551 [0.0334, 0.0794] |
| Health lost | 256 | +0.0632 [0.0335, 0.0914] | +0.1513 [0.1098, 0.1922] |
| Termination | 73 | +0.1585 [0.0664, 0.2523] | +0.2747 [0.1709, 0.3860] |

The score is the sum of log probabilities for the next reward and continuation conditional on that reward. The enriched rows overlap, and must not be combined to estimate an average-traffic gain. Removing retrieval changed the most likely look at **0 of 793** moments. Total variation between the look distributions averaged 0.00098 on the random sample. Its effect through the chosen location alone was tiny, −0.000004 nats. This rules out a large effect in this intervention. It tells us little about whether the eye uses its other inputs. On the 73 selected terminations, the *direct and indirect* effects of memory together actually reduced the log score by 0.0527 [0.0184, 0.0870] nats. Access to evidence can hurt a forecast. The ordinary replay and selected counterfactual branch agreed to 0.000007 mean absolute reward score error. [Protocol](EYE_ROUTE.md) · [Detailed paired results](route_2_32.json)

The small gaze response has a positive sensitivity control. On the same 256 ordinary moments, removing the **whole** incoming belief changed the most likely look 10.9% of the time. Blanking the spatial record changed 15.2% and blanking both changed 19.1%. Feeding the same life's eight-step-old belief changed 1.2%. None establishes that flips were useful. The controller can react to history, while the particular contribution of Mamba's external read barely changes the look. [Controls](context_2_32.json)

## At 7.68M

The new G1 monitor was 0.002136 against 0.001852 on AP1.5. The candidate, v1646, improved termination predictions by 0.390 nats and changed-reward predictions by 0.157, yet lost 0.00264 [0.00125, 0.00405] on the ordinary visual score. The allowed visual loss is 0.0002. The rule refused the candidate. The incumbent v1021 stayed in service.

During the preceding 2.56M interval the actual mixture with v1021 included a zombie in 35.7% of 731,937 awake sightings, against 16.7% at random and 16.5% from its own center preferences. This is a real shift from v396's 10.2%, although the historical eye at the same age reached 61.2%. Arrows remained difficult, 13.1% versus 16.5% at random. [The new exposure](attention_new_3.json) · [Earlier exposure](attention_old_3.json)

### Did the new reader forget more, or draw worse even when it could see?

At 5.12M observations I re-ran both parents on 24 identical persistent DEV worlds with the CPU equations, the same random noise and all eight denoising levels. The color reader was fit on separate monitor episodes for each encoder. On 4,358 same-life returns the new mean squared error was 0.000966, versus 0.000743 for AP1.5. But the error on visible cells was also higher, 0.000636 versus 0.000387. Hiding the scene added 0.000330 versus 0.000356. The paired difference of these increments was −0.000026 [−0.000140, +0.000063]. Removing spatial answers made the new model’s errors 21.9 times as large on those returns. Useful recall is present. The larger absolute error alone does not identify a memory deficit. [All 24 worlds](views_cpu_new_2_cpu_old_2_24.json)

The same 32 short episodes from the earliest check now showed a small and unresolved difference in the periphery term, −0.000013 [−0.000043, +0.000018]. Their fine term retained a clear +0.000221 gap [0.000133, 0.000309]. These first 64 observations per life are a narrower panel than the full monitor. That is one reason for the [controlled-gaze comparison](CONTROLLED_VISION.md). [Earlier recipe](levels_new_old_2_32.json) · [Joint prototype](levels_new_pilot_2_32.json)

### Evidence about events while awake

At 7.68M the late reward score reversed. The new model lost 0.15004 versus 0.15362 nats for AP1.5, an improvement of 0.00358 [0.00126, 0.00595] per action. Substituting another world’s past now cost 0.00652 nats on late awake decisions, and denying direct retrieval cost 0.00499 there. Both effects were tiny at the preceding checkpoint. A large part of the new signal came from losses of health. Denying earlier lives cost 0.00234 nats while awake, while the same intervention **improved** predictions during sleep by 0.00189. A useful prior can be misleading across lives. [All outcomes](outcomes_3_old_3.json) · [Follow-up on the exact rule](DAMAGE.md)

### The eye through 10.24M observations

The fourth candidate improved termination forecasts by 0.119 relative to its predecessor. It lost 0.00299 [0.00146, 0.00464] on ordinary visual prediction relative to the same incumbent. The guard rightly kept v1021 under its stated threshold. Its actual crop covered 37.3% of geometric zombie sightings that interval against 16.7% at uniform, and touched the HUD 42.9% of the time. The held-out G1 monitor was 0.001825 against 0.001767 on AP1.5. [Training exposure](attention_new_4.json)

## What it is learning across deaths

The 7.68M result led to a stricter [rule-identity test](DAMAGE.md). The same map was never used as its own substitute. The learned agent never got a simulator damage label. History, including earlier lives, was extracted from normal recorded play. The evaluation excludes the default amount of 2.

**An independent past.** On 458 single awake attacks with sufficient health and no coincident achievement, a donor matching the recipient’s damage setting saved 0.270 nats [0.067, 0.480] of actual reward forecast loss over a different-setting donor. AP1.5 scored −0.004 [−0.010, +0.004]. The new forecast log odds favoring the correct nominal amount rose by 0.556 [0.077, 1.049]. The original pairing produced these results in 16 independent groups of four. Only nine groups favored the correct amount. Splitting the result by severity after looking at those groups changed the interpretation.

| Comparison of damage laws | Attacks | Independent groups | Log odds toward the correct amount |
|---|---:|---:|---:|
| Includes damage 1 | 161 | 6 | +1.652 [1.596, 1.821] |
| Only 3, 4 and 5 | 297 | 10 | −0.038 [−0.099, +0.009] |

There is also a smaller, independent effect of fatigue. On 7,193 first-sleep observations, a same-fatigue-period donor saved 0.0100 [0.0043, 0.0162] nats versus a distinct nonstandard value. The earlier recipe scored 0.00038 [−0.00011, 0.00086]. Other game details and donor experiences still differ. [Real-history test](specific_new_3.json) · [Previous recipe](specific_old_3.json) · [Group totals and paired differences](resolution_3.json)

**An intervention within a world.** Change only the recorded outcomes and corresponding prediction errors of earlier unambiguous attacks. Keep the original perceptions, beliefs, queries and all subsequent observed states. Ask whether the predicted odds move toward the amount recorded in that edited history. A positive shift means that the contents of the stored records, by themselves, changed the relative prediction. This does not model the rest of the game under a different law.

| What the memory says instead | Eligible late incidents | Log odds shift toward the substitute |
|---|---:|---:|
| Change from 1 to a higher amount | 113 | +2.191 [1.943, 2.344] |
| Change from a higher amount to 1 | 350 | +0.860 [0.685, 1.053] |
| Change one high amount to another | The same 350 | −0.026 [−0.036, −0.018] |

On the 274 of 463 late cases where **all** edited evidence the model could consult came from a previous life, the original, intact memory saved 0.162 [0.106, 0.223] nats of actual log loss over the edited record. The record edits had exactly zero effect on all 13,678 control forecasts in the 71 edited worlds made before any changed row could have been read, including 88 unambiguous early attacks. Altering the comparison vectors alone moved the odds by 0.618, and altering only what came back moved them by 0.097, against 0.738 for both. These nonlinear effects are separate interventions and need not add.

The early result supports a learned distinction between low and higher damage, including consequences beyond a life. It argues against claiming the model already identifies fine distinctions among high costs. [All outcomes](penalty_3.json) · [Severity splits and mechanisms](changes_3.json)

## Halfway

After 12.8M observations and 6 h 40 min of wall time the new monitor was 0.001828 against 0.001846 on AP1.5. The original guard promoted version 2896. Its gain over uniform was 0.0030 on ordinary visual prediction and 0.164 on termination. The ending visual score fell by 0.023. This readout is logged separately and is not a serving guard. The first four blocks of real 256-frame training continued the new 80% mixture. The changed length does not slow down the publication of moment observations to Mamba. [Actual interval leading up to release](attention_new_5.json)

### The sharper test also changed by halfway

On the same 144 persistent DEV replay at 12.8M observations, the new agent’s late reward loss was 0.12047 against AP1.5's 0.12361. The advantage was 0.00314 [0.00149, 0.00490] nats per decision. Using somebody else's past cost 0.01264 [0.00948, 0.01622]. Losing all earlier lives cost 0.00521 [0.00375, 0.00688]. In awake play the two costs were 0.01424 and 0.00641. Accuracy against the reference was not monotonically improving. At 10.24M the agent was *behind* by 0.00306. [Fourth](outcomes_4_old_4.json) · [Fifth](outcomes_5_old_5.json)

In the smaller sample the first head found the same life's actual paid awakening at 182 of 196 eligible repeat wakings. Its median effective support on those observations was 1.58, compared with 76.9 on ordinary late awake steps. Withholding belief, surprise or ordinary outcome from earlier memories each incurred a measurable cost late in the world. The outgoing action alone still had no reliable average effect. [Matched removal tests](demand_new_5_24.json)

The finer damage comparison also became informative. Among 3, 4 and 5, using a real history with the same damage setting instead of a different one improved the log probability of the actual reward by 0.145 [0.027, 0.307] nats in 297 strict events. The predicted odds favored the right amount by a further 0.287 [0.061, 0.603] in log units. Only ten four-world groups contribute and some pairs of amounts were much harder than others. On 350 later events in the within-world test the relative response to substituting a different high damage amount went from −0.026 to +0.406 [0.337, 0.487]. On the 224 events with all the relevant memories from earlier lives it was +0.415 [0.329, 0.513]. This transfer is specific enough to be useful. It does not imply that the model always puts the maximum probability on the correct value. [Real donor controls](resolution_5.json) · [Record interventions](changes_5.json)

### Can it name the amount?

Conditional on one of the five negative amounts, the most probable bin on 1,029 late clean attacks was correct 69.6% of the time, against 54.8% with the direct read turned off. This includes 566 attacks at the default setting of 2. On the 463 nondefault cases accuracy was only 33.5%, and on 113 attacks at damage 1 it was 1.8%. On the 224 high-damage events in 38 worlds where all accessible clean examples came from previous lives, the answer changed materially.

| Highest-ranked negative amount is correct | 7.68M | 12.8M |
|---|---:|---:|
| Own memory | 33.9% | 48.2% |
| Current life alone | 0% | 0% |
| Most recent negative payment | 40.2% | 40.2% |
| Most frequent negative payment | 66.1% | 66.1% |

At 12.8M the forecast log likelihood benefit of including previous lives was 2.394 [2.091, 2.748] nats on that last subset. Its conditional accuracy advantage over the simple mode was −17.9 points [−36.2, +1.5]. So the learned world used relevant experiences and there is still a plausible substantial shortfall. These diagnostic baselines use all visible negative payments of these amounts, including other causes. They are given the nominal bins and the default. They cannot tell *when* the hit occurs. [Definition](DAMAGE.md) · [Earlier agent](amounts_new_3.json) · [Halfway](amounts_new_5.json)

## At 15.36M observations

The complete monitor reached 0.0016814 against 0.0016598 at the same age for AP1.5. The first full long-block interval averaged 9.00 seconds per 4,096 observations away from checks. The eye changed too. During that interval the 80% mixture containing version 2896 reached a zombie in 54.5% of eligible awake frames. At the end of the interval, that same head lost visual score to uniform by 0.00180 [0.00100, 0.00267]. The candidate improved on the incumbent but was inconclusive against uniform (−0.000011 [−0.000916, +0.000867]). Its event and death gains could not waive the visual test. The original guard withdrew the incumbent. The very next updates used 0% learned looks with the candidate continuing to learn. [Training exposure](attention_new_6.json) · [Independent check planned](../20261227_monitor_cost/PLAN.md)

Across 181,224 late recorded actions in the same 144 held-out worlds, with identical uniform fixations, the reward log loss was 0.11034 against AP1.5's 0.11754. The gain of 0.00720 nats [0.00558, 0.00896] now includes awake behavior. Denying direct contact with previous lives costs 0.00884 [0.00663, 0.01132], denying all Mamba reads costs 0.01475 [0.01210, 0.01761], and giving another world's memories costs 0.01846 [0.01449, 0.02288]. This last cost on AP1.5 was 0.00002 [−0.00019, +0.00024]. These are interventions on the forecast with the same underlying past, not alternative training runs. The sample of repeat wakings still has 182 correct top results out of 196 for the first head. [Matched scores](outcomes_6_old_6.json) · [What was retrieved](demand_new_6_24.json)

### Is there a visual cost of separating imitation?

The 5.12M CPU replay against the joint pilot also finished on all 24 maps. Across 8,002 returns the new model had 17.7% higher color error [6.3%, 35.6%]. Its visible-cell error was 82.2% higher [72.8%, 91.4%]. Subtracting the visible error in each model gave a return cost of 0.001078 against 0.001107. Their difference was −0.000029 [−0.000176, +0.000118]. This is compatible with an early deficit drawing the current image and comparable extra costs when the old scene returns. The eye's starting policy, new action field, key normalization, training stream gradient and numerical implementation also differ. None of this isolates the effect of imitation on visual learning. [Full comparison](views_cpu_new_2_cpu_pilot_2_24.json)

## Which work can be skipped?

**Delaying access is costly on particular events.** At 15.36M the learner had already trained with 256-frame chunks but an update of available evidence every 64 frames. On all 144 persistent DEV worlds, holding it back to the 256-frame boundary costs 0.000235 [0.000097, 0.000382] nats on late rewards. Across the four boundary alignments it costs 0.000274 [0.000146, 0.000408]. Among the 224 repeat wakings where the larger interval suppresses the earlier paid event, the original alignment costs 0.0389 [0.0089, 0.0735]. Among the other 990 where the paid event remains accessible it costs 0.0039 [−0.0001, 0.0088]. The delay costs 0.1162 [0.0665, 0.1704] on first paid wakings too, so direct evidence of a previous payment cannot explain the whole benefit. This comparison replays acquisition from reset. Arithmetic still uses the same short blocks and later writes can react to earlier differences. [Access times](publication_6.json) · [Previous timing study](../20261226_query_speed/WINDOWS.md)

**A withheld eye still carries a useful signal.** The official sixth release reverted to uniform. Comparing both retained policies on the same 32 persistent DEV worlds, the challenger improves the joint score of reward and continuation over uniform by 0.194 [0.143, 0.250] nats on 256 health-loss events and 0.433 [0.283, 0.602] on 73 deaths. The previous head gained 0.149 and 0.303 respectively. These are event-enriched probes. On the 256 uniformly timed moments, the challenger gains 0.0066 [−0.0016, 0.0175], including only 0.000003 [−0.000007, 0.000016] through the effect of Mamba's external recall on fixation. This does not test the visual guard that withheld either head. Nothing was promoted by these diagnostics. [Original distribution](route_6_32.json) · [Offline candidates](standby_6_32.json)

## At 17.92M observations

The seventh interval really used uniform looks. The 3×3 sharp region covered 16.68% of geometric zombie sightings on awake frames, against 16.65% expected from the exact layouts. The candidate still learned from 10,000 additional teaching sites. It was turned down on the visual test, −0.00129 [−0.00234, −0.00027] against uniform. The changed-reward and ending readings were positive. [Actual acquisition](attention_new_7.json)

The full monitor recorded 0.001650 versus AP1.5's 0.001633. Under common uniform histories, the new parent again improved late reward log loss by 0.00544 [0.00365, 0.00734]. Supplying a foreign past to Mamba cost 0.01949 [0.01521, 0.02432] during waking activity and 0.00853 [0.00634, 0.01109] during sleep. Head one returned the earlier paid awakening first in 181 out of 196 opportunities. [All scores](outcomes_7_old_7.json) · [Field interventions](demand_new_7_24.json)

## At 20.48M observations

No learned eye served in the eighth interval. On the held-out release the candidate gained 0.02573 [0.01735, 0.03460] on changed rewards, with a small loss of 0.00421 on ordinary reward. Its visual advantage was −0.00042 [−0.00148, +0.00055], again inconclusive. It stayed in shadow. The full visual monitor scored 0.001649 against 0.001618, a 1.9% higher loss. [Observed looks](attention_new_8.json)

The new model's late reward loss was 0.10124, better by 0.00625 [0.00443, 0.00823] nats at the same age. Swapping histories cost 0.02049 [0.01623, 0.02529] nats overall in this period and 0.02255 [0.01759, 0.02812] while awake. The first question picked the paid event as the strongest prior memory on 186 of the 196 repeat wakings. [Outcomes](outcomes_8_old_8.json) · [Memory interventions](demand_new_8_24.json)

## At 23.04M observations

The visual monitor reached 0.001635. Version 5396 had an inconclusive visual result, −0.00064 [−0.00147, +0.00013] and passed the four outcome checks against uniform. It stayed in shadow. The guards are unchanged. [Acquisition](attention_new_9.json)

Under common uniform looks, late reward loss was 0.09770, improving on AP1.5 by 0.00468 [0.00315, 0.00629]. The costs of blocking earlier lives, blocking the entire Mamba read and borrowing an unrelated world's past were 0.00886, 0.01561 and 0.02174 nats. This advantage now spans the last five checkpoints, with the same maps at each age. It is one learning trajectory. [Outcomes](outcomes_9_old_9.json) · [Evidence tests](demand_new_9_24.json)

## Sensed motion and the action test

Both endpoint models predict the correct displacement on all **1,152 simulated branches** from 192 held-out starting states with six candidate commands each. This includes all 534 successful movements, 234 blocked attempts and 384 wait or interact commands. The new model gave the correct displacement probability 0.99976 on average. AP1.5 gave 0.99974. This is the movement head given the actual observation and a command. It does not measure a policy's choice or enforce that a generated scene will follow the displacement. [Previous](motion_cuda_old_10.json) · [Current](motion_cuda_new_10.json) · [Test code](motion.py)

## Does earlier evidence drive the forecast?

In a separate intervention only the stored consequences and their corresponding signed prediction errors change. The original observations, actions and surrounding events remain fixed. Across 274 later nondefault attacks for which every eligible earlier observation came from another life, a wrong memory cost 1.406 [1.051, 1.793] nats of forecast loss. Within the harder 224 cases that compare only 3, 4 and 5, a false amount cost 0.610 [0.416, 0.845] nats. Its advantage over the true amount in predicted log odds shifted by 1.133 [0.941, 1.358]. Changing only the keys shifted it 0.541 [0.387, 0.728], changing only the contents shifted it 0.663 [0.495, 0.861]. This localizes the effect to both ranking the past and using what comes back. It was still small on ordinary later awake observations without an attack, +0.0002 [−0.0005, 0.0009] nats. This is a model intervention and leaves other evidence potentially in conflict with the edit.

**Correction.** My earlier pre-access control count included zero placeholders for 73 ineligible worlds. On the 71 worlds actually edited there were 13,678 causal controls, all exactly unchanged, including 88 early attacks. I corrected the count at ages 3, 5 and 10 and verified that every other estimate in those reports is unchanged. [Procedure and audit](DAMAGE.md) · [All edits](penalty_10.json) · [Harder cases](changes_10.json)

On the separate 24-world field test, withholding past belief cost 0.00880 nats on late actions, withholding outcome 0.00597 and withholding prediction error 0.00404. Removing either action field in isolation still had no clear cost. The first Mamba question put the correct earlier paid event first on 182/196 repeat wakings. Its effective support narrowed from a median of 122 past observations on ordinary late awake steps to 2.57 on these repeat wakings. Turning the distribution into a single winner cost 0.336 [0.152, 0.514] nats on the 98 first paid wakings. Flexibility to decline or combine memories remains valuable. [Direct interventions](demand_new_10_24.json)

### Physical scene on all 144 maps

Both worlds recall where they have been. In a replay of 359,081 scored cells on the GPU, the ratio of the new world's color error to the old one's on 48,899 returns was 0.980 [0.924, 1.038]. There was no clear difference. This interval is also too broad to conclude parity within 1%.

| Cell type | Cells | New error / AP1.5 | New error without a spatial read / intact |
|---|---:|---:|---:|
| Current | 308,745 | 1.004 [0.998, 1.011] | 1.31 |
| Out of view, same life | 25,541 | 1.027 [0.987, 1.065] | 53.29 |
| Last seen in another life | 17,023 | 0.960 [0.896, 1.032] | 8.82 |
| Revised | 6,335 | 1.035 [0.935, 1.151] | 30.25 |
| Never seen | 1,437 | 1.022 [0.971, 1.078] | 1.14 |

The small cost of disabling spatial answers even on unseen cells argues for measuring possible interference as well as direct lookup. It does not establish recall of an unseen fact. [Full paired panel](views_cuda_new_10_cuda_old_10_144.json) · [Cross-test comparison](comparison.png)

### Chaining at maturity

I repeated the [earlier focus and chaining controls](../20261226_query_speed/FOCUS.md) on eight selected target frames per world in 48 held-out worlds, enriched for returns, using the motor-free parent. Intact color errors agreed with the independent full-panel run at a correlation above 0.99999999. The small control with silence was exact. The table shows relative increases in error when the request at the named round has to be the one it would have made without any answers. The requested real content can still come back. The fourth column applies the same replacement at *each* round, only at the current target, keeping earlier context intact.

| Place | Round 2 | Round 3 | All rounds on current target |
|---|---:|---:|---:|
| Same life, absent from view | +106% [44, 176] | +24% [4, 47] | +224% [126, 351] |
| Revised | +2% [−4, 11] | +92% [54, 165] | +116% [69, 211] |
| Earlier life | −1% [−4, 3] | +2% [0.1, 5] | +6% [−2, 21] |

Round one has no earlier answer and its control had zero effect. There is a real progression within the four queries. A later question depends on what came back, and which round is consequential varies with the evidence. The result is strongest within the current life and on revision. Calling this symbolic multi-step reasoning would overstate it.

The 16 spatial questions favored 7.22 distinct candidates on an average same-life return, out of about 65 available, but only 3.77 beat the null answer. Retaining only the winner raised error by 13.4% [−8.0%, 44.3%] on those targets. Keeping each head’s acceptance probability reduced that to 7.1% [−0.3%, 16.1%]. Pooling answers while preserving individual acceptance signals cost 1.0% [−1.2%, 3.1%]. These effects are less resolved than the dependence on previous answers. They distinguish a variety of preferred addresses from a requirement for independent value mixtures in every head. [Mature reader test](mature.py) · [Measurements](depth10.json)

### The shadow eye at the final checkpoint

On 32 persistent DEV worlds, in a separate replay starting from the same real history and the same 49 candidate windows, version 6021 improved one-step joint reward and continuation log score over uniform by 0.00032 [−0.00153, 0.00240] on the uniform sample, 0.0712 [0.0457, 0.0993] on health-loss events, and 0.1570 [0.0729, 0.2522] on deaths. This was weaker on the last two cohorts than the sixth candidate on the sixth world. The worlds have also changed. Access to recalled moments hardly changes the eye. Withholding Mamba's external memory since reset changed the highest-ranked candidate on zero of 256 uniformly timed observations and three of 256 health-loss examples. This does not imply a lack of predictive information in the memory or later action benefit. [Actual policy](route_10_32.json) · [Shadow policies](standby_10_32.json)

### Where the forecast advantage comes from

A two-part decomposition on the common uniform tape gives an important qualification. Of the 0.00438 nats saved on late reward forecasts, 0.00356 [0.00287, 0.00427] comes from the conditional sign and size of the reward once there is a change. The contribution from anticipating **whether** it will change is 0.00082 [−0.00040, +0.00207]. These are averages over all actions. The conditional term accounts for 81% of the point estimate. On the rarer negative events average precision is actually 0.729 versus 0.737 for AP1.5. The model knows more about what a consequence means here. That alone does not show better danger detection. [Bin decomposition](odds_10.json) · [Scoring and independent calibration](CALIBRATION.md)

### Conditional amount at the final checkpoint

On 1,029 late unambiguous hits with a previous example, the new parent ranked the actual amount first among the five negative bins on 72.6%, against AP1.5's 54.6%. On the 224 higher-damage examples with all relevant earlier hits in previous lives, this was 56.7% [44.2%, 70.6%] against 21.0%. The new model drops to zero there with its direct read suppressed or limited to this life, often predicting the ordinary 2. These are diagnostic conditionals on actual hits. None of these percentages are hit-prediction rates.

| Actual damage | Events | Top bin correct, new | Most frequent earlier negative payment |
|---|---:|---:|---:|
| 1 | 113 | 3 | 113 |
| 2 | 566 | 562 | 494 |
| 3 | 158 | 42 | 106 |
| 4 | 116 | 69 | 58 |
| 5 | 76 | 71 | 48 |

The simple most-common-amount check wins over all 463 nondefault events by 30.2 points [11.9, 46.5]. In particular 110 of 113 damage-1 cases were assigned 2. A genuine log-score gain from the correct law and a substantial confusion between nearby amounts coexist. A diagnostic rule given the bins and the default is not a substitute for a policy. [New](amounts_new_10.json) · [Original](amounts_old_10.json)

### Does the mature model still need frequent access?

Yes, on the specific events. At 25.6M observations the 256-step access schedule still costs 0.000196 [0.000084, 0.000320] nats overall late in a world. The 224 repeat wakings at which a blocked prior award matters cost 0.0682 [0.0250, 0.1207]. When the award remains available, the cost is 0.0038 [−0.0002, 0.0082] on the other 990. Keep access at 64 while optimizing the arithmetic. [Final test](publication_10.json)

The CPU measurement process stopped with signal 15 partway through the probability calibration. It resumed from the 80 completed world files. All 144 are present and the saved forecast checks apply to all. No model training was interrupted.
