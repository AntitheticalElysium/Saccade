# Did a shared question make Saccade a better agent?

**I would keep the design and hold off on making this entire pilot canonical.** The strongest evidence is a new ability to use a particular experience in Craftax. The most important shortfall is getting that experience to determine an action in a maze. The version of the design I would preserve lets a situation, perception, consequence or need be a clue and lets the consumer learn what to ask. I would leave the tying of every projection and the motor’s initialization open.

[Every experiment in order](HISTORY.md) · [How the implementation works](ARCHITECTURE.md) · [Research and primary papers](RESEARCH.md) · [Scores, controls and intervals](COMPARISON.md) · [Methods and reproduction](METHODS.md)

## The decisive distinction

An episode can be present in the store. A supplied cue can find it. A learned question can respond to the right instruction. An answer can change the next question. The controller can still fail to change its action usefully. These are different successes, and we can now measure each in the same model.

![Two different objectives on the same walk](goals.png)

I tested both legal instructions on 386 paired decisions in 10 large mazes. Both objects were previously noticed and absent from the image for at least 65 steps. The teacher gave different commands. I kept each preceding physical trajectory and realized reward sequence identical up to the decision. Each model received the same sampled patch support under the two assignments. These are CPU replays of closed checkpoints. The test exercises choices on recorded histories. It does not score a policy playing the game.

* **Evidence.** Both targets had an actual offered patch in 385 of 386 pairs. A template from the pilot’s own peripheral encoder locates a requested object within two metres on 73.4% of those 772 requests.
* **Learning.** At 2,500 updates the best cross-validated question shifted essentially no attention to the requested item. At 5,000 the shift was +14.8 points [3.5, 26.7]. The pilot went from five pairs correct on **both** commands to 17. Switching the goal changed 62 commands. The benefit of assigning its responses to the intended goals relative to the crossed assignments was 1.4 points [−4.2, 7.6].
* **Positive control.** The earlier motor achieved 157 correct pairs. It had a mature pretrained world, an explicit template in the same code as perception, and experience of its own play. When I changed only the cue supplied to its memory comparisons, it still got 147 pairs right. Changing only its direct goal input gave 40. The comparison establishes that this test is answerable. It does not isolate which training difference taught the skill.
* **Give the pilot a good answer.** Rotating its appearance query toward the target at the same scale gave 23 correct pairs. A stronger visual cue gave 19. Supplying a confirmed sighting in one head per token, leaving other route information accessible, gave **18**, against 12 with a deliberately wrong sighting. The right answer influenced further questions and shifted action probabilities in the right direction. None of these interventions reliably beat the intact policy on solving both commands. The existing controller has a problem on the receiving side too, or the tested head has a different job.
* **The controller's belief can recognize the instruction at contact.** On two lawful replays of the same physical touch under different goals and identical previous rewards, the pilot predicted both binary outcomes correctly in 74 of 93 mazes. The old world achieved 75. This is an easier, different question from remembering where to go.

[How the choices were matched](CONSISTENT.md) · [Earlier motor](OLDER_MOTOR.md) · [What the colors support](TEMPLATE.md) · [Correct and misleading answers](HANDOFF.md) · [World forecasts](GOAL_REWARD.md)

## The strongest reason to keep the new approach

![A causal test of the earlier paid event](event.png)

Classic pays once for waking. At later wakings, asking another world's past changed the reward calculation. This could have been explained by anything that differs between the two worlds. I tested a single record under controlled conditions.

Among 1,042 repeat wakings in 142 worlds, one Mamba head assigned 41.4% of its mass to the earlier waking. Other earlier and later records with **the exact same +1 in the same life** got 1.3% and 2.2%. Withholding the waking record raised the odds of an additional +1 against the actual outcome by 1.74× [1.65, 1.83]. The equally rewarded controls gave 0.99× and 0.98×. Removing the matched transition from AP1.5's original associative table changed the log odds by only 0.00007. The new agent’s intact log loss was 0.030 nats better than the older one on these events.

Moving the payoff and surprise together to another nearby sleeping row largely retained the effect. Moving them to an awake row resembled deleting the payment. The two offsets differ in age too. The result supports using **what happened in a particular situation** with some tolerance about exact timing. It does not demonstrate arbitrary episodic reasoning. More than 500 steps later, the influence on odds remained, while the net benefit in realized log loss was unresolved.

There is also evidence of aggregation. Even with the standard setting excluded from both sides, a donor matching the recipient’s fatigue period improved first-sleep forecasts by 0.0328 [0.0174, 0.0477] nats per transition over a donor with a different unusual setting. The apparent directional advantage for damage size largely disappeared under that harder comparison. We should describe what it learned specifically.

[Event, fields and forecast calibration](EPISODE.md) · [Equal rewards](MATCHED_EVENT.md) · [Damage](HARM.md) · [Unusual rules only](NONSTANDARD.md)

## How the new and previous systems compare

Both pilots started from scratch with seed 1 and reached 5.12M frames, one fifth of the nominal training. All 5,120,000 frame IDs, times, gaze centers and selection probabilities in each matched training comparison agreed. Goals and rewards in maze training differed. The pilot changed the spatial comparison, the Mamba memory and its timing, the motor, the shared projections, and later the active fields. This is an excellent comparison of the resulting systems. It cannot separate the causal contribution of every one of those changes.

| Test | After 2,500 updates | After 5,000 | Reading |
|---|---:|---:|---|
| Craftax, unchanged return in a life | 26.0% more error | 12.5% less | Slow start. Much of the later lead also exists without the direct read |
| Craftax, changed cells | 21.7% more | 10.8% less | Stronger evidence for improved revision within a life, 24.3% less error there |
| Craftax, unchanged earlier-life cell | 1.8% more | 8.3% more | Opposite effects at bright and dim resets. Aggregate unresolved |
| Maze, 11,349 long returns | 3.8% more | 9.8% less | With both direct reads withheld, only 2.5% less at 5,000 |
| Maze, previously seen only from a different direction | 3.9% more | 8.6% less | Useful under the measured camera geometry |
| Craftax, late cost of a foreign past to Mamba | 0.00038 nats | 0.00200 nats | About 92% of the later pooled difference occurs during sleep |
| Maze, corrected history-sensitive command agreement | 41.35% | 44.30% | Better, still below the planned memory effect |

These are paired predictions on the same cases. Map intervals quantify variation across the tested environments given a trained checkpoint. They cannot measure training-seed uncertainty. The visual test uses real history, supplied pose, uniform looks, a prediction at each of eight noise levels and a separate real-code color decoder for each agent. Seven levels have some signal from the target. The decoder sees its true lighting code. This is not a long dream, a complete render or an autonomous return.

**A disagreement with Claude's interpretation.** Dividing the return ratio by the recent-cell ratio suggests the late maze return improvement is smaller than the general image gain. That is true. But the advantage on recent cells almost survives removing the read, and the advantage on long returns mostly disappears. The *same-cell* interaction ratio is 0.925 [0.902, 0.946]. I would not call all the difference a favorable checkpoint. I would also not attribute all of it to retrieval. Walls and floors account for about 82% of the absolute improvement. On 288 returning cells where the target object itself was completely out of view for 65 steps, the new/old error ratio was 0.991 [0.944, 1.038]. The older and newer models both use memory there.

![Craftax, including reset brightness](craftax.png)

At the first frame of a later life the new model's earlier-life error was 54% higher in bright light and 41% lower in dim light at checkpoint 2. The effect was also present earlier. The simulator's light was continuous at all 796 boundaries. In a direct test on 35 short first lives, the previous observation retained about 94% of the bright-versus-dim separation of the real reset code. The first pure-noise forecast recovered about 0.4% in AP1.5 and 1.5% in the pilot, both unresolved around zero. Both predictors shifted a general estimate when memory was available. This calls for a test of world evidence immediately at reset. It is not a demonstrated general memory failure across lives.

[Vision decomposition](VISION.md) · [What is a long return?](OBJECTS.md) · [Reset measurements](LIGHT.md) · [Predicted light](RESET_TEST.md)

## What the motor is actually learning

Claude replaced the stale teacher with the one used for the lessons while this review was in progress. The two teachers disagreed on 3,615 of 21,429 valid maze decisions. I independently reconstructed both. The corrected teacher now agrees on 720,000 possible full labels and on 144,000 independently generated full and memory-limited decisions. The original intervention fails the 10-point criterion either way.

On the 9,591 corrected history-sensitive choices at 5,000 the cost of another maze’s store is **1.94 points [−0.26, 4.09]**. The cost of retaining only the latest 64 steps is 4.85 points. The latter manipulation changes how many candidates compete with the empty option. It also leaves history already carried by the world and belief. The results are much more informative when broken down by situation.

* **Known but hidden target.** On all eligible requests with zero pixels for 65 steps, swapping memories costs 12.90 points for targets previously rewarded on that walk and 0.81 points for others. The paid subset contains just ten mazes. Claude reports 14.1 points because he uses the 25-pixel notice threshold. Both calculations reproduce.
* **A paid encounter.** On 521 comparable decisions, an appearance-independent analysis selecting a query on other mazes found 33% of its mass on the earlier paid pair of frames, 0.38% of the offered patches. Removing those two frames alone barely changed accuracy. Removing nine surrounding frames cost about seven points with a wide interval. Keeping the rest of the memory but hiding the two outcome fields on the payoff row cost 1.54 points [0.36, 3.10]. This is a small, specific exception to saying the motor ignores them.
* **The experience has changed.** Instructions were redrawn to stop the demonstrator's movement giving away the goal. Sensible. On the same large-maze walks watched by the motor, successful contacts dropped from 8,407 to 2,486. Previously noticed, currently small or invisible targets with an earlier success dropped from 54.2% to 13.3%. All exact repeat exposures with conflicting teacher actions occur in the second half. There are only 1,785 large-maze pairs on 27 maps with incompatible advice, both targets completely hidden for 65 steps and matching past rewards.
* **Craftax.** On 1,452 awake history-sensitive decisions, exchanging stores costs 3.58 points, while withholding only rows older than 64 costs 0.28 [−0.73, 1.30]. There is little evidence that *direct* access to the distant past helps the motor here. On 249 selected changes of direction the intact policy gets 8.43% right. With no direct motor read it gets 15.26%. The aggregate command score conceals this problem.

[Teacher correction](MAZE.md) · [Data](EXPOSURE.md) · [Target history and interventions](PAID_TARGET.md) · [Controller comparisons](COMPARISON.md#does-the-motor-use-what-it-asks-for)

## What the architecture does and where it differs from the ideal

The crucial change is allowing any **available** field to act as evidence and letting the question decide what its parts are worth. A need can call up a place. A place can call up what happened. These are related queries over the same experience. Animals have used internal motivational states to select different memories in the same environment. In humans, a reminded event and the reward statistics of its context can separately influence choice. These are strong reasons to permit both routes. [Kennedy and Shapiro, 2004](https://pubmed.ncbi.nlm.nih.gov/15295033/) [Bornstein and Norman, 2017](https://aaron.bornstein.org/cv/pubs/2017_bn_nn.pdf)

There is a principled mathematical precedent for combining partial cues by weighted similarity. I would keep it. The scientific claims get stronger when we distinguish a common operation, a physically shared parameter set, and a fully reusable returned experience. [Search of Associative Memory](https://raaijmakers.edu.fmg.uva.nl/PDFs/Raaijmakers%20and%20Shiffrin%201981.pdf) [Multi-Field Adaptive Retrieval](https://arxiv.org/pdf/2410.20056)

Today the readers are still specialized by their candidate sets and by what they return. The denoiser gets geometrically proposed sightings and its own notes. Mamba gets earlier moments before the current 64-step block. The motor draws patches and can query again. In the motor, exchanging a returned sighting changed the next query by about 25% in norm. In twelve direct Mamba tests an answer moved the upper state by 12% immediately, yet the next queries remained identical. They originate below the point of injection. Stored evidence can change later answers. That is a useful architecture, and it leaves an experiment in genuine feedback open.

Two implementation details deserve attention before integration.

* **Timing of action and consequence.** The row carries the action that led into the current situation, and the outcome of the next action. On 17,784 of 21,429 nonzero Craftax outcomes with a preceding command the actions differ. Keep the incoming action, and settle the executed outgoing action alongside its consequence after the choice. That preserves the information needed to answer which movement worked here.
* **Timing of standardization.** In training the current microbatch's later inputs affect the statistics already used to compare earlier rows. The causal fixture evaluates with those updates disabled. I reproduced a small effect at both ages, including across unrelated streams. Computing with incoming statistics and deferring their update removed the leakage while preserving the final statistics in the test. No tested top action changed. Fix it for correctness. It is a poor explanation for the behavioral gap.

[Re-entry](REENTRY.md) · [Timing tests](TIMING.md) · [How recall is organized](ARCHITECTURE.md)

## The five marks and the next decision

| Original mark | My reading |
|---|---|
| Preserve spatial prediction | **Clears the stated two-checkpoint failure rule.** Slow early learning and the reset issue remain. |
| Learn to ask in service of action | **Fails the maze criterion.** Craftax passes the literal swap test, but direct access beyond 64 steps gives no resolved gain there. Neither global weight search repairs this. |
| Make useful late fields available and disregard noise | **Supported for a particular consumer.** In 72 Craftax worlds hiding surprise raises late loss by 0.000970 nats per step [0.000342, 0.001754]. Hiding both surprise and outcome costs 0.001156. Hiding noise costs 0.000029 [−0.000018, 0.000077]. Raw outcome alone is borderline. The whole principle of adding arbitrary new organs remains open. |
| Share the comparison without material interference | **Unresolved.** Little evidence of conflict on the denoiser. Maze Mamba's point estimate exceeds the guard with enormous uncertainty. The gradient-product measure uses a very small denominator, and there is no matched run with private projections. |
| Learn something about the world in Mamba | **Passes the operational criterion.** The event and fatigue results give it substance. The general advantage in next-reward score is already present before the new agent can read earlier rows. |

The four [weight searches](SEARCH.md) found no three-point gain. Their best held-out changes were 0.2 index points better and 0.4 worse for the worlds, and 1.6 and 2.0 points worse in motor error. This was a narrow test of common adjustments. [The final field test](FIELDS.md) also shows why a single attention weight cannot tell us the value of a field. The pilot eye did not query memory directly, and neither pilot used learned gaze in the observed training frames. The Craftax eye qualified for future use at 5,000. The maze eye was still inconclusive.

### My recommendation

1. **Preserve the evidence interface.** Record the executed action at the right time. Delay the normalization updates. Retain world-specific evidence at resets while avoiding any carryover of body state. Keep the denoiser and Mamba results as serious support for the design. Avoid naming the entire implementation the next canonical AP1 until action and the key-sharing question have a fair test.
2. **I would spend the next comparison budget on two maze arms.** Start both at the current 5,000 checkpoint. One continues unchanged. Give the other the same number of imitation decisions but allocate a controlled share in pairs, using legal, incompatible requests for the same walk. Preserve actual successes. Keep the world tapes and losses fixed between arms, keep ordinary imitation as the only motor loss, and use fresh worlds for confirmation. Check at +2,500 and +5,000. The second pass through a branch has a cost. Profile that before fixing a wall-clock budget. Reserve Craftax for testing the resulting general change and the reset question.

   I checked Claude’s proposed extra fifth against the saved scheduler. For large mazes, natural repeat exposures with conflicting hidden goals and matching reward histories increase from 1,785 to a projected 9,118. Successful contacts would move from 2,486 to 2,472. A further 203,877 decision positions could support a deliberately paired legal request. These opportunities include consecutive decisions in the same episodes. A plain continuation therefore changes both time and evidence. [Counts](future_counts.json) · [Schedule verification](verified_schedule.json)

   A compatible *trainable* sensory cue is the other variable worth testing. Hold it separate from the paired demonstration change. If evaluating initial conditions, start both motors at the same earlier point with the same world, teacher and experience. Switching an initialization on halfway through cannot test development from the start. A full comparison could cross these factors. Use a provided visual cue as a diagnostic, leaving a novel instruction free to evoke a visual feature, a consequence or a place.
3. **Judge the whole chain.** Was the target in the offered memories? Did the right request select it? Did it change the route and then earn a reward under the agent’s own choices? Require the new controller to beat the historical motor in closed-loop play before making that claim. Its earlier mean of 15.46 on large mazes had a median of six, so include stalls. The training goal of common access should permit separate candidates for competing episodes and meaningful abstention. The [equal-budget route experiment](LINES.md) makes a case for letting an answer guide a further spatial query. It leaves the shape of the search open.
4. **Keep the stage boundaries explicit.** Test rankable payoff and time-to-goal information during watching, then test realized return during AL1. A [monitor-only recheck](VALUE.md) found a 7.51-point ranking gain when a tester supplied the distance to a recalled target. This is a reason to test the value pathway later. It is not an AL1 result.

This recommendation preserves the user's original ambition. Give the agent access to experience in either direction. Create situations in which different choices really are required. Let the agent learn the questions through its normal predictive and behavioral losses. The [decision note](DECISIONS.md) describes the controls. [Verification of all 37 native markers](verify.py).

No new training, GPU work, model patch, queue changes or canonical changes were made by this review. Training and the GPU judgments were Claude's. My work used saved data and bounded CPU checks. The details, including the recovered evaluation failure and numerical limitations, are in [Methods](METHODS.md) and [the experiment history](HISTORY.md).
