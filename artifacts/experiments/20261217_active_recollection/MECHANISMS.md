# What the positive results establish

The [study record](PLAN.md) gives the order of questions and amendments. This document separates the routes available to the frozen world, to the new diagnostic readers, and to the actual controller. The [references](SOURCES.md) explain the biological motivations. There is one world here. No fit updates the AP1 backbone.

## 1. Four stores, two ways to ask a question

A location query asks what has been seen at a place. The [learned blend](../20261217_learned_place_read/RESULTS.md) retains the correspondence test, finds distinct eligible earlier viewpoints and combines their aligned reads using fitted coefficients near +0.84 for scaled match and −1.68 for log time. These are reads from compressed store weights. Two visits to one pose can already be superposed in the stored value. A timestamp attached to an address does not recover individual episodes.

I replayed the whole DEV split from reset. The earlier `fit.py heldout` run reused a continuation of the checkpoint's TRAIN stream. Here all 1,009 DEV histories use their recorded AP1 eye tapes with shared G1 corruption and bootstrap assignments. Each arm carries the state resulting from its own writes over 64-frame chunks. The primary estimate pools 305,907 input frames including the first frame of each episode. There are 304,898 transitions. These are separate from the previously reported S1 terrain and dream measurements.

| Read | Pooled G1 | Relative to the original single-view read |
|---|---:|---:|
| Original | .001212479 | — |
| Even blend | .001203139 | −0.770% |
| Newest eligible | .001203097 | −0.774% |
| Learned time alone, within the same correspondence set | .001197976 | −1.196% |
| Two fitted coefficients | .001197983 | −1.196% [−1.343, −1.051] |

The fitted blend won in 809 games. Give every game equal weight and its mean relative effect is −0.60%. On pooled frames the extra gain versus even weighting was −0.429%, versus latest −0.425%. Removing the learned match coefficient after alignment changed the result by about six parts per million, interval spanning zero. Keep the geometry and eligibility test. We have little evidence that *fine distinctions among the surviving match scores* are doing useful work on this checkpoint. See [paired results](independent_g1.json).

The complementary question starts with a sensory example and asks which remembered places resemble it. I used the earlier [memory-in-action acquisition](../20261217_memory_in_action/REPRODUCE.md). This gives a distinct representation of stored content from the four banks at eligible older sightings, the learned camera, and sensed displacement. It is a research cache of accessible evidence. It is distinct from running the newly blended world online. The inverse readout uses two small learned projections into a common space. The query projection takes a peripheral observation. The target projection takes stored features. The positive example is a real observation when the same place returns after an absence of more than eight steps. The contrastive loss distinguishes it from other eligible locations. It sees neither object identities nor downstream rewards. We fitted on 82,572 correspondences. Sensor exemplars in the semantic tests are drawn from TRAIN and picked by class **at evaluation**.

| Test | Result | What the agent was given |
|---|---:|---|
| Identify the precise previously seen address | 8.48% vs 0.90% chance | The actual returning sensory token. Many places look alike. |
| Locate any correct match beyond the view | 95.88% vs 19.69% | A separate example of the type requested, over 14,640 queries. |
| Same, after permuting the eligible addresses | 19.55% | Same exemplars and support, scrambled mapping. |
| No visible instance of the requested type | 94.36% vs 6.29% | 3,799 queries in 924 games. |
| Water with no visible instance | 99.16% vs 10.53% | 494 queries in 339 games. |
| One known location, single exemplar | 93.47% vs 2.58% | 2,052 queries. |
| Just one sighting | 85.71% | Only 28 queries across 24 games. |

[Correspondence](recall.json) · [Offscreen field](where.json) · [Scarce and missing targets](availability.json)

The search covers the 145 candidate positions reachable within eight displacement steps including the current footprint. In the offscreen test only previously observed positions outside that footprint compete, with at least three other known alternatives. Some candidate places were previously occupied or ambiguous. A hit means the requested kind had been seen there. We did not ask whether it still exists, whether it is reachable in the presence of barriers, or which match is best. There were about 42 competing positions on average. The broad query panel averages eight independently sampled cue exemplars, one per attempt. Choosing the query type is an external request. The locator never generated that request.

### A confidence test matters as much as ranking

With the criterion calibrated on labelled positives, the original ranking accepts 91.1% of answerable queries and also accepts 34.6% of the 18,930 unanswered ones. A second embedding trained for agreement on aligned encounters with the VICReg objective lowers those false accepts to 24.5% at 90.3% sensitivity. The simultaneous need to separate locations and recognize interchangeable objects is one reason to question whether a single embedding should be used for both tasks.

Use instead a threshold set by the lowest decile of scores of actual matched calibration encounters, without using the category labels. Keeping the contrastive locator for ranking, the agreement score accepts 73.62% [72.25, 74.97] of present targets and 4.61% [4.21, 4.99] of absent targets. Both accepted and located correctly on 71.99% of present cases. Among *accepted* answers 74.54% are correct in this particular present/absent mix. This does not compare at equal sensitivity to the first two figures. The numerical threshold is a diagnostic operating point, not a proposed rule for the agent. See [absolute scores](familiarity.json) and [calibration controls](conditional.json).

## 2. A memory of the relevant location can change what the eye samples

The explicit cue test uses no desired screen positions or object labels for learning. Sense how the body moved between times t and t+3 and match overlapping physical locations. Use the later observation as the cue for locating that spot in the earlier scene. At evaluation replace this cue by a separate example. The current view has 62 terrain slots after excluding the body centre. The model sees the noisy periphery and, depending on the arm, the prior screen record and earlier place evidence. The linear feedthrough of the current observation was subtracted from the cached record, up to the precision of cached features. Each feasible 3×3 glimpse gets the summed probability of its constituent positions. The choice is the highest mass window. This is a directed search experiment. The autonomous eye uses a different prediction task and samples a distribution.

On unique returning targets, the matched recent-evidence model scores 76.53%, with place content 86.66%. A clock and support mask alone give 76.21%. Clean periphery retains a gain of 8.36 points. Querying the original model while hiding only values no longer seen for more than eight frames brings it down to 74.76%. On those same 311 searches, replacing a single target value by a different game's supported value from the same time gives 58.20%. Replacing a different supported position gives 86.33%. The paired cost of corrupting the specific target was 28.14 points [23.26, 33.13]. At gaps over 64 the corresponding difference is 34.33 points on only 67 searches. On ordinary queries, hiding only the older values gave no measurable change. Evidence from still visible places explains much of the broad effect.

### Interference

A false attraction is a miss that includes the position of an earlier target which is no longer there. To test that failure, require a different current location still matching the query. One example is sampled per eligible time before seeing the model choices, and the old and correct locations are checked with the simulator. Of 17,838 examples across 905 games, only 162 involve a gap over eight frames. The result applies mainly to *recent* competing memories. There are 1,720 cases with just one legitimate current target. Different rows in the following table belong to distinct panels.

| Training and input | Ordinary hit | Unique returning hit | Conflict hit | Misled by stale location |
|---|---:|---:|---:|---:|
| Recent evidence, one correspondence per scene | 88.50% | 76.53% | 87.70% | 2.22% |
| Add memory | 91.97% | 86.66% | 90.96% | 4.23% |
| Add memory, teach the simultaneous view instead | 87.12% | 71.86% | 90.52% | 1.94% |
| Recent evidence, all overlapping places | 90.24% | 76.69% | 92.14% | 1.49% |
| Add memory, all overlapping places | 93.31% | 88.59% | 93.05% | 2.94% |
| Add memory, all overlapping and simultaneous pairs | 92.27% | 82.96% | 93.50% | 1.64% |

All overlapping pairs give a legitimate gain over the matched recent reader on unique returns, +11.90 points [8.15, 15.86]. Stale attraction increases 1.45 points [0.88, 2.11]. The mixed objective retains +6.27 points [3.04, 9.46] over the dense recent reader with a small difference in stale attraction, +0.16 points [−0.25, 0.56]. These are descriptive differences against one common control, with an extra target in the mixed objective. Additional correspondences are cheap geometric pairings of data already encoded. No additional environmental observations are required. A model can succeed more overall while following an obsolete trace more often. This is a reason to measure both.

[Search](orient.json) · [Specific replacement](remove.json) · [Conflicts](conflict.json) · [Supervision time](exposure.json) · [Dense pairs](dense.json)

## 3. Which old observations should persist?

We can test an information limit before changing any trained bank. Place successive observations of one identified address in order. Use the last 32 before a return after an absence. Train only to predict the next peripheral token. For evaluation, separately fit a reader of terrain from a sensory token and light on clean TRAIN observations. The diagnostic is about static terrain. A creature temporarily hiding the ground can itself be essential for threat prediction.

| Reader of uncompressed sightings | Last view obstructed | Clear update witnessed | Update from a repeated pose |
|---|---:|---:|---:|
| Events | 1,955 | 5,743 | 774 |
| Latest | 81.33% | 97.34% | 95.87% |
| Even blend | 87.77% | 30.80% | 9.69% |
| Learned log age and phase | 84.45% | 89.01% | 60.72% |
| Also score content | 93.86% | 90.23% | 65.63% |
| Score content and pooled context | 91.76% | 90.79% | 75.71% |
| Ordered scalar update from content | **95.09%** | **97.72%** | 91.86% |

The log-age model fits its own parameters here. These figures do not measure the AP1 banks' G1. The ordered model initializes a location from its first observation. On every subsequent observation it adds a learned fraction of the difference between the new evidence and the previous estimate. The coefficient is a small network of the local token and light, trained without visibility labels. There is no time threshold or explicit rule for an obstruction. The average weight of the last observation is .148 on obstructed examples and .828 on confirmed changes. The accuracy gain versus latest is +13.76 points [11.76, 15.98] for obstructions, +0.38 [−0.02, 0.81] for changes, and −4.01 [−5.99, −2.20] on the repeated-pose subset. Forcing a constant update gives 83.73%, 93.70%, 64.73%. Including a bit indicating whether the eye covered the sighting hardly changes the point estimates. It is not a test of adding the sharp payload.

The factual terrain reader can score lower on some subsets because the held-out image may be much darker than the stored observation. Among changes never observed before the return there were just 13 clear cases. No reader retrieved the new class in those 13. Inferring unobserved developments is a dynamics problem. This exercise is silent on the cost of maintaining a full per-address store. [Witness tests](witness.json) · [Ordered update](updated.json)

## 4. The shared-code mechanism

The original two-route test asks a controller that has seen two resource sites to walk four steps and interact. A previous pickup determines which option still pays an achievement. We reverse both the sides and the earlier pickup, then run each option with 16 paired environmental draws. It is possible to solve this task by remembering where things were and reading the current inventory. In 254 eligible games at t=22 the broad route scorer with place memory earned .787 vs .482 for the visible version. Swapping just two stored endpoint values inverted the choice. Yet switching only the wood-counter slot in the screen record dropped return from .795 to .227 in the stricter complete-crossing subset. Exchanging every other record slot moved it to .792. The record really did contain a shortcut.

To remove it, we started the water-first game with one unit of wood and the tree-first game with none. After collection, the body walks away from the old site, inspects both possible destinations and returns. All four histories must agree in command sequence, movement, received scalar reward and recent images including the inventory. Nothing is overwritten after initialization. In this version the same place scorer scores 50% on the decisive cases. Exact location knowledge alone cannot select the goal.

For the additional training we made a diagnostic distribution of nine combinations among five opportunities. Tree and water never occur as the offered pair in this supplemental training or calibration, though both are familiar from AP1. There are 512 TRAIN roots for fitting and 128 separate TRAIN roots for early stopping. At 26 steps 469 and 118 roots respectively survived the checks. The 62-step versions add more examples. All supervision comes from actual simulator returns. The initial worlds and offers are designed to require recall. This is a much stronger teaching signal than ordinary demonstrations. The 256 fresh DEV roots have the tree and water pair and a different starting inventory and equipment. These keys are disjoint from the first two controlled panels.

The belief-based alternative stores a completed event as the state after motor command and the next corrected state, plus action, movement and scalar outcome. Each proposed command step queries this history, including a learned null, and predicts a residual reward. Exchanging the first event on the calibration layouts reduces accuracy from 96.8% to 3.1%. Reconstructing the event with the opposite old scene above the HUD reduces it to 12.5%. Swapping just the HUD gives 87.4%. Switching an unrelated event leaves 96.9%. This is real use of earlier sensory evidence. The particular retrieval computation then fails on transfer.

The shared alternative performs the following computation.

1. Use the two projections from real revisits. An observation is encoded by one projection. Stored place content is encoded by the other. Their dot products are meaningful across the two formats.
2. For each proposed command, use the previously trained route forecaster's actual three spatial attention maps to pool those projected store contents. Conditional predicted movement changes the query positions as the option unfolds. No ground-truth endpoint is passed to the network.
3. Score each completed event by its executed command and observed reward. The learned weights and a null define an average of the corresponding projected pre-action scenes for each screen location. This pooling currently does not vary with the proposed option. Repeated equal command and reward pairs are grouped algebraically for speed. A check compares against summing the individual events.
4. Compare each of the three proposed spatial reads to each of the 81 remembered screen tokens. Only here does the recalled information become option specific. Feed the 243 similarities, proposed command embedding and original reward prediction to a small residual reward predictor. Learn the attention and predictor on actual returns. The scorer is shared across both offered routes. Item identity, the earlier interaction index, whether either option repeats an achievement and the response direction are withheld.
5. Execute the highest scoring route separately per fit, then average its realized return across tapes and fits. Training scaffolding supplies the alternatives. There is no goal cue at test time.

Unlike a directed retrieval of an arbitrary exact episode, this compression loses the order of earlier events with equal command and reward. It compares the current candidate to a pooled template. The test cannot establish that this structure is enough for continual learning. The comparison with the belief reader changes both the representation and read architecture. Random matched projections, swaps and empty-history interventions test some rival explanations without equating those architectures.

[Original two routes](nocue.json) · [Inventory intervention](localized.json) · [Equal inventory](hidden_nocue.json) · [Event reader](variation.json) · [Earlier scene intervention](isolate.json) · [Shared-code test](matched_education.json) · [Repeat](matched_hidden_game.json)

## 5. Does the same ability predict behavior on broader distributions?

There are three distinct tests in [the earlier investigation](../20261217_memory_in_action/RESULTS.md). A forced choice involving little visible evidence, a selection from action sequences that an imitation policy would actually consider, and real interaction from resets create very different demands. The motor utility tests here reuse the first two settings. The live experiment varies gaze under one unchanged motor ensemble.

### Reward prediction and action discrimination

Take one set of eight proposed sequences in a real history. For each option let its error be predicted discounted return minus the actual mean discounted return obtained over 16 simulator draws. Then

    mean squared prediction error
      = squared mean error across the eight alternatives
      + mean squared error of the differences from the panel mean

Only the differences can change which command sequence ranks first. The following changes compare a fitted reader of completed events against an equally parameterized residual fitted on the frozen forecaster's own state alone. Each readout has three fits. Their per-decision scores are measured independently before averaging. The panels contain 3,027 natural starts from 1,009 games. Forecasts are trained at five steps and scored at seven.

| How the payoff is learned | Total MSE | Common part | Differences | Change in attained return |
|---|---:|---:|---:|---:|
| Only the executed continuation | −.001958 | −.002816 | **+.000857** | −.00107 [−.00412, +.00195] |
| Eight branches at the same start | −.001328 | −.000661 | **−.000667** | +.00263 [+.00025, +.00507] |

The contrast error intervals are [+.000329, +.001388] and [−.000850, −.000491]. With sequentially proposed commands the direction holds for both contrast errors, though the attained-return effects are inconclusive. On 62,747 actual five-command DEV continuations the first reader really did reduce forecast error, from .07628 to .07404. Its fitted last-eight alternative got .07631. Truncating the all-history reader to eight events at test time got .07999. Its first-step MSE also fell from .01633 to .01575. An accurate average, such as knowing that the game is going well, can coexist with poor discrimination of which action is better.

These are two matched *within-recipe* contrasts. The pretrained scorers, targets, numbers of sites and training signals differ across rows. The sign change is evidence for teaching contrasts between options. It does not isolate simulator branching as the only cause. Branch labels are research instruments. An imperfect AL1 imagination may not produce the necessary contrasts reliably. [Prediction on actual sequences](observed.json) · [Decomposition](separate.json) · [Natural payoff](episodes_natural_dev_q.json) · [Branch-trained payoff](episodes_p_dev_q.json)

### Direct transfer of the shared matcher

A deliberately difficult negative control took the two-route matcher, weights and all, from the diagnostic world to eight unrestricted seven-command sequences sampled at the same natural starts. Achieved reward fell from .43812 to .31807 [difference −.13095, −.10996]. Even eliminating the matched feature by setting it to zero scored only .35213. The residual had adapted to a world with one distinctive prior interaction and much greater prospective rewards than ordinary play. Its score MSE rose from .0837 to 3.77. Do not deploy those weights.

I then held the learned sensory projections, selection over past events and route attention fixed. A fresh value MLP and action embeddings learned to predict the actual per-step and total payoff on the original 16,704 broad TRAIN sets, with selection on 1,440 separate calibration sets. A control of the same shape trained with no comparison feature. This fitted arm reached .44105. Compared with the original frozen scorer the gain is +.00292 [.00157, .00432]. Compared with retraining the control, +.00097 [−.00021, .00221]. Its contrast MSE does fall from .03001 to .02971 [difference −.000418, −.000175]. Permuting supported addresses reduces reward by .00156 [.00017, .00305]. So the network uses the representation and gets a small prediction benefit, while the additional decision benefit over the fair control remains uncertain. Reorganizing the grouped attention for efficiency reproduced the same frozen choices on 99.97% of decisions per fit. [Zero-shot failure](unstructured.json) · [Refitted utility](utility.json)

## 6. A changed rule is a different test

Real TRAIN and DEV replays are run twice with the same keys and commands. Change the amount obtained from drinking, +1 or +2 up to the ordinary cap. Require a different earlier source, the same nine screens before the later test, matching path and scalar reward, and a readable difference in both targets. These restrictions leave 26 DEV histories. The most recent different frame was 44–298 steps earlier. AP1's fixations are yoked. At test, sixteen paired draws per side assess the generated increment. A probe fitted to ordinary TRAIN observations recognizes the actual counters correctly in both real continuations. The model generated no +2 under either history. It generated +1 on 96.4% of the changed histories. The continuous projection onto the alternative outcomes also stays near the usual answer. Substituting the changed side's belief, record, place read or broader history separately gives no rescue.

An offline reader gets two real possible futures and chooses which is consistent with the observed history. Its optimizer sees 150 sets of paired histories under the two regimes and selects a stopping point using 36 others. This is a privileged discrimination task, much easier than drawing the change. The content attention gets 67.3% across matched sides, at chance when limited to the last eight. The mean reader also gets 67.3%. The version without commands gets 80.8%, with individual fits ranging from 48.1% to 80.8%. A direct linear decoder of the regime also gets 75% from average absolute changes in the peripheral tokens. The time for which particular counter states stayed visible could explain the result. An action-specific rule inference claim fails these controls. [Support](rule_dev.json) · [World draws](law.json) · [Direct decoders](rule_probe.json) · [Attention](probe_read.json) · [Average](probe_mean.json) · [Without commands](probe_actionless.json)

## 7. Testing both arrows between memory and gaze

The eye tests below are complementary to directed cue search. The eye is given no externally specified task. All candidate sensory features precede the new crop. The actor and the belief do receive it afterwards.

### What one earlier fixation did for the world

From actual DEV histories choose one witnessed return per eligible game. If possible choose a site whose content changed during the earlier visit and was seen again before leaving. Require confirmation of that content on the return. This intentionally enriches the sample for hard cases. Compare a random earlier window covering the site, a completely disjoint sharp window, and the same covering window degraded to peripheral resolution. Recompute subsequent state, the temporal context, and the place writer. Intervening actions, observations, scheduled looks and noise remain identical. Then transplant the covering branch's current memory reads into the disjoint branch, leaving the rest of that branch as it was. This intervention transplants the full read tensor, not a single token.

| Correctly drawn terrain upon return | Disjoint | Same location blurred | Sharp | Transplant only the store read |
|---|---:|---:|---:|---:|
| All 950 games | 90.21% | 91.16% | 91.42% | 91.42% |
| 600 witnessed changes | 85.00% | 86.50% | 86.92% | 86.92% |
| 350 stable | 99.14% | 99.14% | 99.14% | 99.14% |

Two matched physical draws per game. The 95% interval for the all-game gain over disjoint is [+0.68, +1.74] points. The 21 games with positive differences all come from the changes. None showed a negative hit-rate difference with these seeds. The read transplant reproduces every game's hit count. Target latent MSE improves from .04212 to .03697. The same-location blur comparison accounts for only .26 points [0, .53] in hit rate, though latent MSE does improve by .00096. The separate sharp-patch prediction metric has no clear gain. It uses one actual fixed noise realization per game broadcast over the pair of physical draws. This is evidence for where an extra representation enters the write. The cropped image, its encoding and position can all contribute. There is no proof that high-frequency detail explains most of the gain. The existing [place value computation](../../../saccade/model.py#L865) adds projected glimpse states to the slots of the corresponding peripheral cells.

Did the eye learn to seek these opportunities? The published S1 tape covers the specific last prior site on 10.63% of observations vs 9.48% under uniform sampling, a difference of +1.15 points [−0.91, +3.16]. At least once during the last uninterrupted visible period it covers 59.79% vs 66.42% under independently sampled uniform gaze. Only two of the 21 sites identified retrospectively as benefiting from forced targeting had been fixated at that last moment. Selection of these sites uses the future, and intervening policy reactions were fixed. These are opportunity diagnostics, not instructions to always look at a changed tile. [Returns](return.json) · [Actual gaze](timing.json)

### Can the eye learn when that evidence is useful?

The 1,800 eye TRAIN games and 300 calibration games are disjoint from the 1,640 previously used for motor fitting and selection. Each role samples an ordinary point and additional outcome or return opportunities per episode, deduplicating overlaps. The study covers at most the first 256 observations. It has 8,185 TRAIN, 1,367 calibration and 4,579 DEV decisions. At each we evaluate all 49 legal looks. On DEV this gives 224,371 alternatives across 1,009 games. All arms use the same factual prefix at a decision. The current eye uses AP1's learned location rotations and own current-block calculation. Temporal adds physical attention history. Integrated uses the current learned place read in that pass. The temporal arm uses the learned prior for the current read, leaving previous temporal keys intact. A separate ablation replaces that read on the same weights. The recurrent variant reads four depths through a shared recurrent query. These readers train on frozen features. They test access to information, not how end-to-end policy gradients could change the world.

| Fixed-history difference | Ordinary next visual | Changed reward | Terminal continuation | Expected one-action payoff |
|---|---:|---:|---:|---:|
| Published v3521 vs uniform | +.000904 | +.11138 | +.27363 | +.000088 |
| Full place vs temporal | −.000052 | −.00162 | −.00376 | +.000017 |
| Full place vs current-only refit | −.000038 | −.00056 | −.00352 | +.000002 |
| Full place vs own prior intervention | −.000002 | −.00090 | −.00008 | +.000003 |
| Recurrent full vs recurrent temporal | +.000027 | −.00328 | +.00506 | +.000018 |
| Motor priority vs full | +.000195 | −.07939 | −.08955 | +.000288 |
| Four comparisons vs all 49 | −.000017 | +.00200 | +.00288 | −.000014 |
| Eight outcomes vs first | +.000008 | +.00098 | −.00136 | −.000014 |
| Ordinary-only training vs enriched | +.000140 | −.02673 | −.05218 | +.000096 |

Higher is better. First three columns are scores in log units on different panels with different scales. The payoff column integrates the fixed motor ensemble's probability of each action against 16 fresh simulator outcomes for all 17 actions. All 49 fixation probabilities are integrated. The 1,009 ordinary sites include only 417 with more than .01 separation between actions. The maximum possible payoff gain if given future outcomes and choosing the best crop for the same motor policy is .00527. The visual metric is noisy. Choosing a window with one draw appears to give +.01043 on that draw and only +.00261 on an independent draw. The centered signals correlate .369. Even so, the v3521 visual difference from uniform has interval [.00056, .00134]. The new full eye versus temporal interval is [−.000088, −.000018]. It is a tiny regression on this probe. The recurrent variant has some positive signs on returns and continuation with worse changed-reward prediction.

The four-label experiment uses the same set of scenes, all 49 *inputs*, and four randomly selected target windows per update, with common channel scales estimated on dense training data. It is an information check, not a runtime comparison or a reason to change AP1's schedule. The action variant uses a third target, the immediate expert command log probability under a frozen motor ensemble. The changed-reward and terminal regressions are credible. Checking the same trained head without adding the motor score recovers much of the loss. Matching entropy scene by scene still leaves a −.0446 [−.0624, −.0280] terminal effect. Reducing the sampling temperature alone cannot account for the result.

The published eye includes a zombie on 93.8% of the enriched sites containing one. Uniform covers 19.5%. Preserving where it typically looks but breaking the pairing with the actual scene gives 48.8%. On the ordinary subset its zombie coverage is about 86%. On the enriched sites skeleton coverage is only 11.3% vs uniform 13.7%, arrows 31.3% vs 16.7% and cows 16.7% vs 15.2%. These are crop overlaps, not object recognition. Motor priority cuts zombie coverage to 39.4%, with 52.2% after matching the concentration of the same network's prediction-only policy. The trajectory test is important precisely because the one-step payoff signal is small. [Full contrasts](eye_contrasts.json) · [Resolution](headroom.json) · [Location and entropy controls](direct.json)

## 8. Separating a memorable event from a memorable command

The 95.3% result on the held-out combination has a particularly dangerous shortcut. There is a single interaction and every such interaction pays. A learned scorer can attend to the command alone. [Direct inspection](mechanism.json) confirms that more than 99.95% of the earlier-event attention goes to the first encounter in each fit. Zeroing reward in the history weighting makes almost no difference. An eligible single-interaction test demonstrates memory for the scene associated with an action, and leaves the binding of the reward unresolved.

### First break it

A new set of 128 DEV roots crosses resource pairing with equipment. Four variants of each condition cross spatial placement and previous outcome. Movements, commands, payout sequence and recent images must match in all four. The assessment runs every route in the engine under 16 paired tapes. Reward is counted through the first death. Correctness requires the two route values to differ by more than .2 in every variant and the superior route to switch under each independent reversal. This threshold only defines the decisive evaluation subset. The payoff comparison includes all eligible cases whether or not decisive.

| Earlier experience | Decisive roots | Belief-based reader | Shared code |
|---|---:|---:|---:|
| Familiar pairing, training-like equipment | 114 | 94.9% | 99.6% |
| Held-out pairing, same equipment | 103 | 51.5% | 99.3% |
| Held-out pairing, low inventory | 103 | 46.4% | 96.0% |
| Same equipment, four extra interaction attempts | 72 | 51.6% | 60.8% |
| Low inventory, four extra attempts | 72 | 48.6% | 55.8% |

The belief history lost 43.69 points [40.99, 46.23] on the held-out combination at matched equipment. Switching the inventory caused another 5.10-point drop [2.69, 7.58]. The shared code lost 40.49 points [38.71, 42.16] in the 71 eligible matched low-inventory roots when later unrewarded interactions were introduced. Erasing rewards then pushed accuracy down a further 4.75 points. This is neither a general test of Mamba nor proof that its state contains no information. It exposes the different generalization of two frozen-reader architectures. [Paired conditions](crossing.json)

### Then change one part

Hold fixed the two sensory projections, the whole world, the route forecaster, the command embeddings and the map from matched content to return. Fit just the 265 parameters of the earlier-event scoring network and a null logit. Both sides start from each of the three shared readers. Give one side additional experience with only a single interaction. Give the other side one to three additional, randomly timed, unrewarded interactions after returning to the junction. Both use real simulator responses. Match the training roots, internal noise, gaze histories and stopping protocol. The resulting intersection contains 379 fitting and 95 calibration roots, four histories each. The selector sees executed action and obtained reward in every prior step. Its only target is the future return objective including differences between options. The world and the forecaster are frozen, so there is no other path for this training effect.

| Same test after fitting the 266 parameters | Single attempt training | Additional attempts |
|---|---:|---:|
| Familiar pairs, simple history | 99.6% | 99.6% |
| Held-out pair, training equipment, simple history | 99.3% | 99.3% |
| Held-out pair, low inventory, simple history | 95.6% | 96.0% |
| Four extra attempts with equipment | 57.8% | 99.2% |
| Four extra attempts without equipment | 55.0% | 95.5% |
| Delayed initial success and 5–7 extra attempts | 54.0% | 97.7% |

On four extra attempts at low inventory, the decision gain is 40.51 points [38.58, 42.42]. The earned return rises from .534 to .926, +.392 [.370, .411] on all 73 eligible roots. Accuracy on each of the three individual fits was 89.9%, 100% and 96.5%. Removing the reward signal at retrieval gives 50.9%. Transferring the reward to a missed interaction gives 50.0%. Swapping just the earlier map with the other experience gives 4.9%, while switching only the counter rows gives 95.1%.

### A further attempt to break the result

There were 96 unused controlled DEV keys. Delay the first interaction by 1–4 steps and use five to seven unsuccessful attempts. **None were eligible at 26 steps.** A one-unit difference briefly appeared on the drink counter around frame 21. We required an identical visible history and retained the failed eligibility audit. We replayed those same 26 commands and random keys, verified all 27 images byte for byte, then waited ten more steps in the game. We required identical raw screens throughout the last 12 observations. The manipulation still leaves an earlier counter difference as well as the distant memory itself.

At step 36, 45 root sets qualified for the payoff comparison and 40 for accuracy. On those 40 the gain was 43.75 points [41.44, 45.83]. All three fits exceeded 93%. On the 45 the change in actual return was .505 to .909, +.405 [.375, .431]. Moving the reward to an unsuccessful attempt produced 50.0%. Zeroing it produced 50.2%. Swapping just the upper sensory field at the successful encounter produced 2.3%, swapping the old counters 97.7%. Each intervention changes the prior-event branch alone, with the current world and option-side queries held fixed. The first-event sensory manipulation is specific to the original successful command, not to all HUD traces in the other frozen inputs. [Full causal controls](negative.json)

This establishes transfer of the binding under the tested ambiguity. It is still an engineered task with only one relevant paid encounter and a constrained menu of paths. A temptation would be to regard it as an episodic index. Its temporal weights are functions only of each past command and pay, and its query-dependent comparison happens **after** averaging. A permutation of the completed event tuples leaves the summary unchanged. If the order of two apparently similar interactions matters, this branch alone has no way to recover it. This mathematical restriction does not apply to Mamba's current belief.

## 9. Back to unrestricted choices

Does the trained ambiguity selector increase payoff when there is more than one useful experience? Reapply both selectors to the natural seven-command proposals, with the original two-route value function, a common broad value function, and separately matched broad refits. Both the sensory match and the event weights remain frozen during value fitting.

| On 3,027 held-out decisions | Single-interaction selection | Selection after unsuccessful encounters |
|---|---:|---:|
| Attention on positively paid past commands | 28.58% | 67.48% |
| Attention on positively paid past interactions | 28.01% | 45.90% |
| Original two-route valuation, attained return | .31794 | .31651 |
| Same broad valuation, attained return | .44111 | .44068 |
| Refit broad valuation to each, attained return | .44115 | .44089 |
| Subset with several previously rewarded commands, refit | .35111 | .35066 |

The change after matched refitting is −.00026 [−.00109, +.00056]. Among 2,495 starts with several previously rewarded commands it is −.00045 [−.00138, +.00050]. Against retraining the valuation without any retrieved evidence it is +.00082 [−.00042, +.00209]. These results rule out a large effect of merely shifting attention toward paid events under these conditions. The selector learned a real dependency, but the general agent has several potentially relevant experiences and often enough current evidence already. [Matched tests](adjusted_decision.json)

### Let each option query the past before pooling

In the paired reader above, a historical scene's weight depends on its previous command and reward, and the comparison with the proposed route takes place after averaging. We also tried the other order. To fit the same long past on the device, project the 81 sensory positions onto the leading eight spatial directions of the previously trained comparison weights. They retain 72.6–75.6% of squared weight energy, which does not give a bound on lost task information. Each candidate command step now compares its three projected spatial reads to the eight components of **every eligible event**. A learned projection of this 24-number match modifies the logit of that event ahead of the softmax. A learned null can take the mass. The comparison head receives the retrieved matches, its proposed action and the existing forecast. The calibrated command/reward attention is the shared initialization. The matched alternative uses the mean match over steps and options to choose one common distribution of earlier events. The amount of input evidence, objective and optimization schedule are identical.

The conditional attention moved. The mean total variation between an event distribution and the panel average was .178, excluding the null. Yet the conditional reader earned .44042 against .43979 for a matched shared reader, +.00063 [−.00026, +.00156]. Forcing its attention to be common at test time cost .00020 [−.00042, +.00085]. Rotating which proposed route's score directs retrieval cost .00037 [−.00028, +.00105]. Retaining only eight recent events had no clear payoff effect. The matched head without history earned .44007. The richer reader reduced contrast error versus removing its read but was slightly worse than the fitted shared reader on that error. Two fits stopped at the epoch limit or close to it, a third preferred the first epoch. The claims concern these frozen features and finite fits. The policy does not yet earn its extra computation here. [Conditional retrieval](conditioned.json)

## Interpretation

- An associative relation can be learned entirely from observed self-motion and appearances and then transferred between an earlier event and a potential future. The additional task used simulator branches to teach the value of the relation. Learning an address, learning when to consult it and acquiring action utility are separable.
- Memory matters to directed gaze, especially when the cue is available and the relevant spot is returning. A predictive eye still needs a reason, previous to looking, to care about that cue. More memory inputs alone did not produce the reason.
- Looking can improve a later memory read even when high acuity is not essential. The ordinary eye does not target all opportunities for future recall. The benefit of one forced earlier look is distinct from the expected value of sacrificing its other look.
- A useful design needs to distinguish something seen, an action attempted there, the observed outcome and the identity of the candidate now being evaluated. The same learned sensory space is a plausible link. A generic scalar preference for paid events is insufficient. Keep experiences from factual trajectories distinct from hypothetical outcomes in a dream.
- For a future agent, the compelling test would be independently proposed alternatives whose relative utility changes if one real, older encounter is replaced. The interventions here establish this conditional capacity only under controlled offers. In particular, the controlled pairs do not show an autonomous goal generator, long-distance planning, knowledge across lives, continuous 3D geometry or adaptation to an unseen causal law.

## 10. Autonomous evaluation with the predictive eye

The 320-game experiment varies only how a single look is selected on each observation. In each game the same three-fit **sight:goal** motor ensemble controls all six trials. They begin with shared reset state, first fixation, random action draws, gaze quantiles, noise and simulator keys. After the first differing decision their histories evolve independently. The intervention is therefore a choice of eye over whole trajectories. No cue, location label, frozen expert future or reset window is supplied during play. Return is undiscounted through death or step 256, unlike the discounted route metrics earlier in this report. This is an existing imitation controller in the simulator. We are not training or evaluating AW1.

| Gaze | First 64 reward | Full reward | Mean steps | Alive through 256 | Achievements |
|---|---:|---:|---:|---:|---:|
| Uniform | 8.003 | 12.451 | 195.6 | 21.6% | 13.25 |
| Published v3521 | 8.108 | 12.765 | 201.9 | 26.6% | 13.53 |
| Current-only refit | 7.988 | 12.449 | 197.1 | 21.9% | 13.25 |
| Temporal refit | 8.138 | 12.613 | 199.4 | 23.8% | 13.39 |
| Temporal plus place | 8.102 | 12.665 | 200.4 | 25.0% | 13.45 |
| Temporal plus place plus motor credit | 7.998 | 12.767 | 202.0 | 26.9% | 13.54 |

The prespecified differences in full return were +.052 [−.267, +.355] for adding the current place read to temporal, +.216 [−.125, +.526] for full versus current-only and +.102 [−.209, +.435] for adding motor credit. The latter finished +.0025 [−.350, +.375] from the published eye. That difference is unresolved. The published eye repeated its immediately preceding crop on 12.1% of consecutive decisions vs 1.9% under uniform and 3.3% with motor credit. Relative to published, the latter traded away threat coverage on the fixed test with no established real payoff gain.

A second script checked the exact reset order, identity of the actions at the first observation, valid action and fixation ranges, first terminal indices, total reward through each horizon and the actual achievement flags. [Six-way contrasts](live.json) · [Independent raw replay accounting](play_checks.json)

After inspecting the six-way data, I reserved all 689 other DEV reset keys for the single published-versus-uniform question. The two eye policies do not use the temporal denoising cache or place read in their input, so the confirmation runner avoids computing them. The first eight paired trajectories reproduced the six-way experiment exactly before the confirmation started. Additional groups were evaluated in batches of 24, with the padded final lanes discarded. The keys exclude all 320 from the six-way experiment. Reward on the 689 was 12.480 versus 12.530, difference −.050 [−.274, +.184]. Survival was 26.71% versus 26.27%. The comparison neither confirms a gain nor establishes equivalence. Pooling both groups descriptively gives +.066 [−.126, +.262] reward. See [replication](replication.json).
