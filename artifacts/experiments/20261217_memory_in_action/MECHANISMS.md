# Which part of memory changes a decision?

This study separates **what is stored**, **which previous encounter is used** and **where a proposed action asks for evidence**. It also asks whether knowing the place implies knowing what an action there is worth. The tests use one frozen AP1 world with its own published eye. The motor and option heads were fitted for this experiment. They are outside Saccade's canonical training graph.

## One computation shared by several comparisons

```text
Recorded or live observation through t       Prior views through the eligible write
      │         │             │                      │
      │         │             └── four native stores, queried at earlier viewpoints
      │         │                                      │
      │         └── Mamba's corrected belief            │
      └── periphery, crop, light, S4D and past actions  │
                │                                      │
                └──── present perceptual field ── stored features by relative address
                                      │
                     proposed command + private recurrent state
                                      ↓
                          conditional attention or null
                            ↙                    ↘
                    predicted reward        predicted displacement
                           │                     │
                           │            rotate the NEXT query
                           │             on the same field
                           ↓
                 discount and add on this option
```

The learned camera's phases were inverted in the observed odometry basis. Rounding to the measured unit recovered all 62 world slots exactly in this environment. Maximum offset residual was 0.03061. The 145 query locations span the support of eight measured increments. No command specifies a target cell to the attention heads. The old sensory controls attach first, delayed latest, immediate latest or mean values to the same coordinates. The four-store version evaluates the actual four ridge regressions at the most recent **eligible** viewpoint and takes the appropriate slot. It never inserts a proposed movement, reward or imagined location into the real map. This is an experimental interface to the frozen weights. It differs from AP1's native drawing lookup. The integer address calibration, planar motion alphabet and orientation used to grade interactions are specific to this test environment. A continuous or partially observable pose would require different support and uncertainty handling.

The reference gets corrected belief, periphery, glimpse, light, fixation, the record projection, the last eight actions, learned movement frequencies and the same projected current observations. It has historical information. “Memory” in the tables means **extra access to stored places**. It is important to compare both removing this access from a trained readout and giving a second network the chance to solve the problem without that input.

## Predicting achieved movement changes where to read

Eight templates were used for training. A separate short panel reorders movements. Another tests six movements followed by an interaction. The last two panels use naturally occurring command strings from TRAIN, with a common terminal command imposed by the test. The ordinary panel has 3,027 starts across 1,009 DEV games. Each option is executed on 16 common simulator tapes. Results are the average across three independently fitted choices. The reward discount is 0.997. Higher is better.

| Read and transport | Trained templates | Unseen five | Unseen seven |
|---|---:|---:|---:|
| Present evidence, assume requested movement | .2839 | .1649 | .1937 |
| Store, assume requested movement | .2932 | .1745 | .2106 |
| Store, parallel spatial queries | .2874 | .1564 | .1867 |
| Store, no explicit shift | .2905 | .1531 | .1875 |
| Present evidence, predicted movement | .2832 | .2179 | .2479 |
| Store, predicted movement, allow gradient into shift | .2972 | .2278 | .2721 |
| Store, predicted movement, stop gradient at shift | .2970 | .2317 | .2730 |

The two selected readouts differ in where a gradient is stopped. The directly matched gradient-flowing pair recovers the pattern. [Calibration](selection_old.json) · [Trained templates](options_old_old.json) · [Disjoint five](options_old_5.json) · [Seven](options_old_7.json) · [Additional matched controls](strong.json)

With stop-gradient on both sides, sight alone scored .2834, .2193, .2481. The respective four-store advantages were .0137, .0124 and .0249. With the same movement forecasting and access schedule, directly reusing the delayed sensory token scored .2968, .2259, .2676, and the uncompressed mean scored .2942, .2251, .2677. On seven steps the store beat the delayed token by .0054 [.0014, .0096]. Immediate sensory access gave .2706. The last comparison is inconclusive.

There are three separable effects on seven-command routes.

1. Forecast movement helps even if there is no extra archive. A route may run into something before a turn. The following command should read from the predicted position.
2. The same movement-aware system benefits from additional observations of locations. Removing just the offscreen part from the selected readout costs .0158. Reversing the spatial placement of stored values **only where both reflected addresses exist**, preserving ages, support and the current percept, costs .0514. Feeding incorrect information is a more destructive intervention than refusing a read. The difference from a separately trained visible reference is .0251.
3. Movement prediction should shape the query during training. Switching an already fitted fixed-shift readout to predicted motion at evaluation raised its seven-step reward just .0061. A readout trained with predicted shifts gained .0624 over the fixed-shift readout. Artificially substituting the fixed shift into that trained head dropped reward from .2730 to .2054. Across 16,214 active blocked routes mean absolute error on the **whole sequence's reward** rose from .1449 to .1978. On 6,263 clear routes it went from .0999 to .1008. Blocked requires a step with zero displacement on over 80% of the tapes. Clear requires under 20% for every attempted movement.

The probability-weighted rotation, its unit-length version, a phase at the mean displacement and the most likely displacement gave .2730, .2731, .2733 and .2720. The data support anticipating motion failure. They provide little evidence that a distribution is essential to this particular choice in Classic. The full forecast remains a sensible reference because uncertainty matters in less discrete settings. [Interventions, including CPU versus GPU agreement](motion.json)

## Where the last read goes

![The same commands with one changed retrieval query](query.png)

The two remembered sites were outside the view at step 26. Step 21 was the latest write-eligible observation, and both were also on screen at step 24. The two sites had no creature covering them at the selected write. In all 16 executions the fifth movement failed, the last movement succeeded and the interaction paid +1. The model predicted less than .002 cells of progress for the blocked attempt. Its three fits all switched their highest-weight address from the tree to the grass when only the last spatial phase was replaced. Removing the tree alone reduced the mean reward forecast from .945 to .406. Removing the grass gave .947. This is an illustration of *forecasting*, not proof that the maximum-value proposal chosen by the agent always goes to that tree. The weights are the policy's retrieval attention, distinct from the eye's fixation. [Trace](example.json)

The illustration is selected for effect size. Of 157 outside-view separating cases with a successful last movement, it was the only one with mean observed reward above .9, prediction above .6 and drops larger than .2 under both deletion and redirection. The example is recent enough for other temporal evidence to exist. General support comes from the full panel.

| Final-read control | Broad diagnostic | Last movement succeeds on all tapes | Also outside view |
|---|---:|---:|---:|
| Separating routes | 2,533 | 1,204 | 157 |
| Weight on reached / nominal site | 18.8% / 1.3% | 18.2% / 1.8% | 36.7% / 1.9% |
| Increase in final reward absolute error from redirecting | .0247 | .0389 | .0160 |
| 95% interval on increase | [.0195, .0296] | [.0294, .0474] | [−.0003, .0344] |

One ordinary start per game, eight offers. All executions agree on the final **position** and survive the approach. The two possible interaction sites differ and have keys. The broad version adds the final *requested* heading, which can fail if movement is suppressed. Requiring the last step to succeed in every execution removes this ambiguity. The offscreen subset shows a clear change in attention and forecast sensitivity. Its accuracy effect is unresolved. Across those 157 trials deleting the reached location changes predicted reward by .0251 on average, versus .0008 for deleting the nominal location. [Location](localization.json) · [Address redirection](pointer.json) · [Stricter subset](strict.json)

## A separate problem inside the existing world's retrieval

![Original viewpoint support explains most stale answers](source.png)

A small diagnostic trained on separate games decoded the present terrain from the four stores with 99.56% accuracy over 59,067 clear returns. On 2,779 returns after a witnessed change the last eligible store read was 97.09%, a raw latest sensory memory 97.27%, the per-place mean 91.29% and the first observation 0.23%. These are *surface labels*, which were never given to the policy. The comparison is selected for a difference between the first and last known state. It does not mean an arbitrary first impression is 99.8% wrong. [Probe comparison](fresh.json)

To locate the gap to actual drawing, the original 310 changed-return cases were replayed. We added 286 in 220 separate DEV games, with no overlap by game with the first group. These cases require a clear previous sighting of a change, another clear return after a gap greater than eight frames, and no second unseen change at the return. The key contrast holds history, earlier reads, gaze, command, location, noise and the current four regression matrices fixed. Only the queried viewpoint and local slot are changed. S1's terrain classifier grades the world's two draws. We do **not** feed the true terrain to the resolver.

| Source for each eligible archived cell | Original | Separate games | Combined |
|---|---:|---:|---:|
| Native AP1 read | 66.9% | 70.6% | 68.7% |
| Latest eligible viewpoint, same four stores | 84.0% | 86.9% | 85.4% |
| Direct vector from the last eligible write | 90.3% | 89.5% | 89.9% |

Only 568/596 changed cells qualify for the intervention. A recently occluded footprint can still block it. The rest contribute to the overall result. Among the 568, the native selector's chosen viewpoint mapped to the correct address in all 568 checks. In 135 cases that particular viewpoint had never observed the new state. Native accuracy on these was 21.9%, versus 86.3% with the newer address. The other 433 went from 84.3% to 87.2%. The first group explains 87 of the net 99.5 extra correct drawings in the addressable subset, about 87%. The distinction is between knowing **where** to read and knowing **which observation** to trust. Substitutions were view-wide, so effects can cross slots. The 197 examples where the anchor already agreed went from 88.8% to 88.6%.

The gap between rerouting and direct vectors leaves room to improve regression or the representation it mixes. A direct vector includes its original context and uncertainty. It is an intervention, not a claim of perfect storage. Unchanged, eligible archived cells scored 95.85% and 95.72% (difference −.13 points [−.55, +.27]). The control comparisons do not test the frequency of these rare changes in a random game. [All read controls](placement.json) · [Selected viewpoint histories](lineage.json)

### Can the preference for a newer observation emerge?

Every observation after a break in coverage supplies a label-free target in AP1's coarse sensory space. The candidate observations at that same address are scored with two inputs, phase agreement and log elapsed time. The two coefficients start at zero. Neither has a sign constraint. Train the soft mixture to minimize squared error of the **return observation**. Use its largest contributor to query the actual store. This separates choosing the support from deciding which variable matters on that support. It is an inductive bias toward spatial correspondence. No change indicator, episode reward, terrain label or explicit newest-first preference is provided.

On 40,000 TRAIN returns the two standardized coefficients converged to +.012 and −10.836. At equivalent addresses, elapsed time dominated the small residual variation in camera angles. On 185,871 DEV sensory returns, the joint mixture had MSE .14607, time alone .14607, spatial agreement alone .17927, and a literal latest observation .15359. This test rewards reconstructing sensory input, which can include common lighting changes. It gives no evidence that the learner has understood object permanence or knows how to discount a short occlusion.

On the longer matched drawing replay, 2,873 of 2,874 substituted addresses across whole views were **identical** to the latest eligible pose and slot. Reuse was allowed only for identical entire views. The single differing view was run again with the original control checked exactly. Reranking resulted in 85.23% [gain +12.76, +20.47 points over native]. Reading the newest gave 85.40%. The fitted score has learned a steep temporal preference here. A hard maximum near this solution is empirically indistinguishable from a recency rule within the short histories. The softer integration gains in sensory MSE have not been established for the denoiser.

Applying the learned score from reset, so earlier retrievals could affect later store writes, led to 85.23% again. Earlier substitutions changed 13 terrain predictions across 10 views relative to intervening only at the last instant. Two were in the changed cohort and canceled in the aggregate. The independent learned-address schedule covers 137,757 substitutions in 21,706 views during 108,962 context updates.

[Fit](kernel.json) · [Sensory validation](registration_dev.json) · [Address equality](address.json) · [Latest-read intervention](reranked.json) · [Prefix schedule](feedback_schedule.json) · [Earlier reads also feed new writes](rolling.json)

## The same motor command can have several meanings

The earlier placement experiment changed the identity of the command and of the rewarded event together. Here all relevant actions are the same INTERACT command. We replay every recorded game used in the panel, temporarily clear prior recognition flags at each transition, and check that recombining the old flags with newly triggered events recovers recorded achievements, motion, termination and reward. The test asks which physical interactions would be eligible to pay a bonus if that achievement had not paid before. We verify 304,898 recorded transitions and the outcomes of the old branch panel. These evaluator labels never enter a readout used for choices.

The causal intervention removes the +1 reward input on the earlier successful interaction while holding all vision, actions, other feedback, record and gaze fixed. The comparison removes an equally large +1 on a **different successful outcome of the same command**. The query is a later physical repeat with no new award. This creates an inconsistent feedback history. It reveals which previous signals a network relies on. The correct game rule can still be inferred from the visual evidence that an action succeeded, even if its reward input is deleted.

On the native GPU recurrence the probability of a large reward at a repeated opportunity was 18.23% after withholding its own prior bonus, versus 4.52% after withholding the other bonus. The mean difference was +13.70 percentage points [12.79, 14.64], 2,653 cases across 682 games. It was +13.72 points where the corresponding reward came first and +13.70 where it came second. With more than 96 steps of delay the difference was +19.40 points. Different event types dominate the longer subset, so this does not imply that a longer delay helps.

| Repeated outcome | Cases | Own bonus removed | Other bonus removed | Change in points |
|---|---:|---:|---:|---:|
| Drink | 293 | 62.3% | 0.9% | +61.4 |
| Defeat zombie | 277 | 29.9% | 1.7% | +28.1 |
| Defeat skeleton | 150 | 45.3% | 18.6% | +26.7 |
| Eat cow | 305 | 28.4% | 8.6% | +19.8 |
| Stone | 521 | 4.9% | 3.5% | +1.4 |
| Wood | 646 | 1.1% | 1.1% | −0.05 |
| Coal | 229 | 10.2% | 10.8% | −0.67 |
| Iron | 137 | 3.1% | 3.1% | −0.05 |

The remaining small cohorts, including saplings, are in the [native GPU results](binding_native.json). The [CPU reference](binding.json) differed on the main effect by .002 percentage points. Its largest absolute output deviation was .0230 across the two quantities and three input histories. This is evidence for an outcome-specific historical signal. It is inconsistent with a single flag meaning “this command has paid already.” Retrieval and distributed recurrent state remain possible mechanisms.

### A strong probe can give a misleading first impression

The two altered corrected beliefs differ. A linear classifier trained on *differences*, holding out entire games **and** the particular pair of outcomes, identifies the missing outcome with 96.5% accuracy versus 50.5% from timing alone in 1,900 examples balanced on order. That test uses both altered histories. A behaving animal never gets the difference vector.

A separate logistic readout was trained on **unaltered** TRAIN beliefs to predict the set of achievements already obtained. It receives one state at a time. For the two previously paid items, count how often it assigns the lower probability to the one whose reward was withheld, averaging the two edits per case. On the same balanced examples this yields only 54.6% [53.9, 55.2]. This second question changes both the supervision and the input. It demonstrates why the first number cannot be interpreted as 96% useful recall. The regression objective reached tolerance after a numerical change of coordinates. The earlier two iteration limits gave 54.5% and 54.6%. [Contrast diagnostic](identity.json) · [One-state readout](single.json)

### Does a choice account for an old outcome differently?

There are 1,423 eligible decision points in 696 games. Keep all place reads and imagery fixed and change only the corrected belief provided to the fitted route head. Across opportunities to earn the relevant bonus, the change in predicted reward from withdrawing the corresponding versus another +1 is −.00031 [−.00100, +.00030]. Only 1.62% of choices differ between those histories. In 500 cases making that bonus newly available would change the optimum materially. Under that hypothetical payoff schedule the effect of the corresponding versus the other feedback edit was +.0012 [−.0032, +.0051]. The average value of the best alternative on those cases was .8855.

It would be unjustified to infer the route scorer discarded the *same* signal that matters to drinking. The composition differs strongly. Of the 1,423 decision points 616 concern wood, 512 concern stone and 174 concern drinking. Suppressing reward in a familiar world gives no instruction that the game will pay twice. An agent can sensibly trust its visual history. Identifying effects of a changed reward law requires experiences in which a change in contingency really predicts the future. This is a useful target for continual-learning experiments. [Choice edits, native](gpu_binding_choice.json) · [CPU](binding_choice.json) · [Cohorts](cohort_plans.json)

## Revisiting the older writers and selection ideas

The place-memory study originally had to choose between per-cell storage and multiple per-view stores. Here a deliberately restricted comparison holds the reader, address support, write delay and clock fixed. A separate head was trained on **per-place means** of ordinary peripheral vectors with fixed movement transport. We grouped repeated writes by calibrated location, constructed alternative codes, solved the ridge problem and switched only its memory input. Match quality measures recovery of the per-place means, not current terrain. Environment-specific entity labels played no role in the solve.

| Mean-trained head reading | Old eight | Unfamiliar five | Unfamiliar seven |
|---|---:|---:|---:|
| Direct per-place mean | .29583 | .16972 | .20217 |
| Vector-HaSH, 2,048 features | .29579 | .16978 | .20206 |
| Mutually unbiased blocks, 256 | .29474 | .17043 | .20078 |

The sparse HaSH code changed around half a percent of choices and matched the mean control closely. The two 256-feature variants changed roughly 6–7% of decisions, with small effects on aggregate return. The mutually unbiased construction lost .00139 [−.00260, −.00025] on seven-step choices. Typical binding counts here were small, with median 157 and maximum 948 at decision time. This is a very different test from the full episode writer, with no learning through the solve and no cost comparison at scale. There is no reason to swap the production stores on this evidence. [Recovery error](compression.json) · [Behavior](compression_value.json)

Earlier unconditioned ranking suffered from selecting several redundant recent frames. Here a network issues its next read after the preceding evidence and conditional movement. Parallel and no-shift alternatives kept much of the score on familiar templates and failed under reordering. This identifies the value of sequential address changes in a *policy*. It does not establish a solution for the denoiser's old sparse top-k competition.

A resource comparison used uncertainty from the visible-only ensemble, with thresholds fixed on validation. On the seven-command structured routes the disagreement threshold selected 64% of decisions and retained .0214 of .0269 reward advantage. On free seven-command proposals the corresponding excess over unscheduled use at equal frequency was only .0015 [−.0008, +.0039]. No such threshold is being recommended as a general gate. [Structured](consult_old.json) · [Free](consult_p.json)

## An additional check away from the selected examples

After the discovery replay and its feedback test, use every S1 request in 128 different games, sampled by game from those not used in either changed-state drawing panel above. The two coefficients and all neural weights remain fixed. S1's sampling distribution includes repeated requests. This check is independent of the two targeted drawing panels by game, while still using DEV. It is not a rerun of all 30,000 S1 requests.

| 2,790 requests, 128 games | Count | Native | New read | Change in points, 95% interval |
|---|---:|---:|---:|---:|
| A return after observing the change | 115 from 23 games | 71.74% | 93.48% | +21.74 [11.05, 30.82] |
| All other clear, stable archived places | 2,616 | 97.02% | 96.92% | −0.10 [−0.33, +0.14] |
| All clear archived places | 2,731 | 95.95% | 96.78% | +0.82 [+0.19, +1.44] |
| Recent places | 162,921 | 98.64% | 98.64% | 0 |
| Clear terrain overall | 169,033 | 98.057% | 98.071% | +0.0145 [+0.0042, +0.0253] |
| Creature kind in the exact target cell | 3,224 | 41.87% | 41.87% | 0 |

There was eligible evidence to rerank in 448 requests. The reader's terrain labels changed on 54. The same edit lowered peripheral MSE from .016341 to .016319, a change of −.000022 [−.000049, +.000007]. Creature recognition is deliberately strict and only serves as a paired check. The metric differs from following an entity in a local neighbourhood. This sample had no clear archive returns where the last clear observation was already out of date before the world saw the new target. It cannot tell us whether prioritizing a recent anchor hurts after a second unseen change. The gain is concentrated and concerns events that occur rarely. [Ordinary sample](ordinary.json)
