# What the last day of Saccade experiments established

26–27 December 2026 · [Spatial belief and AP1.6 review](RESULTS.md) · [Independent recount](ledger.json)

**My recommendation.** Keep one encounter store and allow the consumers to ask different questions. Keep the denoiser's multiple rounds, flexible weighting and the right to decline. Continue to give the motor an early state. Try the single eight-layer stack divided around the look as the simpler baseline for AW1. Keep the two-state version as its control. Leave the motor-to-eye message experimental. There is evidence that the message changes where the agent looks, and little evidence so far that those changes help it play.

![The four principal policy designs, cost of processing and value of the message](../20261227_aw1_refinement/decision.png)

## What I missed in the handoff

I checked the conversation from the request to optimize through the correction to stop the second initialization. The original questions were about what each memory consumer had learned, whether the expensive parts mattered, why the same motor could not refine its own plan and guide attention, and whether pretraining needed expert supervision. The previous answer stopped at the run status. Here are those answers, including the failures and the limits on comparison.

The completed work is one from-scratch Craftax AP1 with one completed AW1 continuation. The interrupted second initialization ended at update 62 of 1,250 and is excluded. The original models and optimizer state remain available. No canonical architecture change was made by this study.

## 1. Where expert experience belongs

```text
Ordinary experience   view, executed command, sensed movement, actual consequence
                                     │
AP1                      train the world, belief, shared memory and predictive eye
                                     │
                       checkpoint with no motor and no imitation target
                                     │
AW1                   continue those losses and teach private motor weights
                       on voluntary actions from the demonstrator
```

An expert can generate the trajectory that AP1 watches. AP1 needs to know which command actually happened to learn its consequences. AW1 additionally treats the expert's chosen action as an answer to imitate. Disabling the teacher readers and making motor construction fail preserved all 172,032 compared input observations across the two domains and cold and resumed starts. This does not establish a recipe for video with no action stream. The older discussion of unlabelled video was a detour. [Stage checks](../20261226_query_speed/AP1.md)

The shared pilot had stored the incoming command beside the consequence of the outgoing command. These often differ. In the new run I kept the incoming command and settled the actual outgoing one only once the next outcome arrived. I also deferred changes to the scale of features until every stream completed its backward pass. Earlier predictions were unchanged when future commands, rewards and frames were replaced. These are substantive corrections in addition to the software speedups. [Checks and limitations](../20261227_ap1_shared/PREFLIGHT.md)

## 2. Which optimizations were real?

| Measurement | Reference | Changed | How to read it |
|---|---:|---:|---|
| Same Craftax learner at 64 observations | 2.078 s | 1.694 s | 18.4% saved, 24 timed updates, reference repeat 2.085 s |
| Same maze learner at 64 | 2.912 s | 1.824 s | 37.4% saved in a four-update screen |
| Completed Craftax AP1 | 14 h target | 14 h 21 min | 12 h 48 min of active updates, 23 min in eye checks and about 69 min in other costs |
| Motor computation at 64, excluding shared world | 63 ms packed | 55 ms split | Two literal full calls cost about 101 ms |

I changed how memory comparisons, their gradients, temporal attention, state projections and eye computations were executed. The intended candidate sets and roles of the losses stayed the same. In the matched Craftax screen peak allocation fell from 3.89 to 3.67 GiB. The real full run peaked at 3.86 GiB. In the numerical study a repeat of the unchanged training itself drifted, so the tests could not certify 1% equivalence. The full comparison is between **recipes**. It cannot attribute the new world's quality solely to running faster. [Measurements](../20261226_query_speed/RESULTS.md) · [Attention and camera numerical failures](../20261226_query_speed/NUMERICS.md) · [Wall clock](../20261227_ap1_shared/wall.json)

**A cheaper way to choose fewer memories was risky.** The motor receives 5,120 sampled patches per decision in training and 8,192 in the ordinary exam. That changes the competition with the empty option. On 2,337 decisions in which the maze instructor used old information, reading all patches gave 46.56% agreement versus 46.94% with the smaller training draw. This does not make the history interchangeable. Among 456 decisions on only four maps with one to ten eligible observations of the hidden target, those observations got into the sample 45.3% of the time at 5,120 and only 21.3% with a promising 2,560 approximation. I retained the training budget and the existing exam. The train/test difference in abstention odds remains. [Sampling assumptions and controls](../20261226_query_speed/SAMPLING.md)

**When evidence becomes readable matters.** Training through 256 observations and making new records accessible every 64 are compatible. At maturity a 256-only refresh cost just 0.000196 nats per late action, but 0.0682 [0.0250, 0.1207] on 224 repeat wakings where an earlier paid waking was hidden by the change. On 990 repeat wakings where it remained available, the cost was 0.0038 [−0.0002, 0.0082]. Keep the earlier publication. [Original window control](../20261226_query_speed/WINDOWS.md) · [Final replay](../20261227_ap1_shared/publication_10.json)

## 3. Depth, focus and several memories at once

These are three different capacities. Chaining means that an earlier answer helps form a later request. Focus means a request can distribute weight over one or many entries or decline them. Parallel retrieval means that several requests can bring back different material in the same round. A list of attention peaks alone cannot tell which matters.

| Consumer | What we changed while holding the evidence fixed | What happened |
|---|---|---|
| Denoiser, completed AP1 | At the target, use questions from the no-answer computation, but still return real answers | Same-life hidden color error rose 224% [126, 351]. Revised places rose 116% [69, 211]. Earlier-life effect +6%, unresolved |
| Denoiser, layer-specific | Do this at just one round | Round two mattered strongly on same-life returns (+106%). Round three mattered on revised places (+92%). The first round, which had no earlier answer, was unchanged |
| Denoiser, focus | Deliver only the highest-weight candidate | Same-life error +13.4% [−8.0, +44.3]. Preserving acceptance probability reduced the point estimate to +7.1%. Evidence for depth was much stronger |
| Mamba, completed AP1 | Observe the first head at ordinary awake steps and at repeat wakings | Effective support fell from about 122 observations to 2.57. The earlier paid event ranked first on 182/196 eligible repeats. Forcing one winner cost 0.336 [0.152, 0.514] nats on first paid wakings |
| Maze motor, original joint pilot | Make all 32 requests within a stage and layer take the same blend | Accuracy fell 4.11 [2.31, 5.95] points on 9,591 history-sensitive decisions. Keeping only the strongest third round still lost 3.96 points |
| Craftax motor, split AW1 | Share one distribution or block follow-up in the 48-map subpanel | Shared answers cost 0.0158 nats, while the later-question effect was +0.00087 [−0.00158, +0.00368] |

The mature denoiser's 16 requests favored about 7.2 different real candidates per same-life location, out of about 65 available. Only 3.8 beat the empty option. Its distribution can carry confidence even where its peak is sharp. The original sharpness search had a naming error. A later finite 50× multiplier still did not make every head deterministic. The hard selections above use actual winners. [Depth and focus, both domains](../20261226_query_speed/FOCUS.md) · [One misleading waking](../20261226_query_speed/FIRST.md) · [Final denoiser](../20261227_ap1_shared/depth10.json) · [Final Mamba](../20261227_ap1_shared/demand_new_10_24.json) · [Motor interventions](../20261227_aw1_refinement/main4_routes_48.json)

On the prior maze motor, a single third-round silencing did most of the damage. That observation alone would make pruning look attractive. Preserving only that round still hurt, and so did forcing independent questions to accept the same answer. Counting different top memories, forcing equal mixtures and cutting the feedback between rounds answer different questions. I would optimize how the scores are calculated before trimming the addresses they can retrieve.

**Why Mamba differs.** Its question in the completed Craftax model is computed below the layer where its answer enters. On a fixed sensory tape, an answer can affect later layers and the next stored content, but the lower querying layers cannot use that answer to reformulate their next request directly. Three reads in successive layers remove this restriction. They still draw on the same old evidence. Three iterations are not three independent observations.

**Should the key be fixed?** Resetting the motor's learned comparison matrices to their old values changed individual choices while barely moving average accuracy. We did not compare training from scratch with a frozen key, separate keys, and a learned shared key. Nor did we rule out interference later. Keep the common interface and learnable projections pending a meaningful difference. A fixed coordinate code in [Vector-HaSH](https://doi.org/10.1038/s41586-024-08392-y) is a precedent for a particular structured architecture, not a validation of freezing all fields here.

## 4. What the motor-free AP1 learned

![Matched forecasts across the ten ages](../20261227_ap1_shared/trajectory.png)

At 25.6M observations the new model had **4.3% lower late reward log loss** than AP1.5, 0.096972 versus 0.101349. Earlier-life evidence alone was worth 0.00949 nats per late action. Another world's plausible records cost 0.02171 versus 0.00019 for AP1.5. The effect was substantial while awake and remained during sleep. In the earlier fifth-length pilot about 92% of that penalty came from sleep. The advantage developed unevenly and was present at each of the last six checkpoints.

Across all 362,880 transitions the reward loss fell from 0.10338 to 0.10102. On the 181,224 late transitions the reduction was 0.00438 [0.00284, 0.00603] nats. The late loss for continuation given reward fell by 0.00031 [0.00011, 0.00051]. The gains survived scoring only awake transitions. On another 24-world intervention, withholding earlier belief cost 0.00880, removing the earlier outcome cost 0.00597, and removing its prediction error cost 0.00404 nats. Taking out either action field alone had no clear cost. The effects could overlap. They cannot be added.

The stronger causal evidence concerns injury severity. In 16 matched groups and 458 clean attacks, using another world's history with the right damage setting instead of a different nondefault one saved 0.891 [0.405, 1.364] nats on the actual outcome. In the more difficult comparisons among 3, 4 and 5 alone the saving was 0.386 [0.132, 0.753]. Editing only recorded consequences and their signed prediction errors moved forecasts toward the substituted amount. When all relevant examples were in earlier lives, those false high amounts cost 0.610 [0.416, 0.845] nats. Changing just the keys and changing just what was returned both mattered. All 13,678 pre-access control forecasts on the 71 actually edited worlds were unchanged. My first count included zero placeholders on 73 untouched worlds. That denominator was corrected and the other estimates were rechecked.

The agent has not mastered the laws. It ranked the exact nominal amount first in 72.6% of 1,029 late clean hits versus AP1.5's 54.6%. On 463 nondefault cases it was right only 40.0%, behind the simple mode of earlier payments at 70.2%. On 113 damage-1 cases it picked 2 on 110. Among the 224 high amounts for which the clean examples came from earlier lives it improved from 33.9% to 48.2% to 56.7% at checkpoints three, five and ten. No equally clear transfer appeared for fatigue. Roughly 81% of the aggregate improvement concerned predicting the sign and size of change. Better detection that anything would happen was unresolved. [Law tests](../20261227_ap1_shared/DAMAGE.md) · [All outcomes](../20261227_ap1_shared/outcomes_10_old_10.json) · [Calibration](../20261227_ap1_shared/odds_10.json)

Late continuation loss conditional on the reward fell from 0.003846 to 0.003539. Visual monitor loss was 1.71% **higher**, 0.001628 versus 0.001601. In physical colors on 48,899 returning cells the new/old error ratio was 0.980 [0.924, 1.038]. The difference is unresolved. Removing spatial recall raises same-life return error 53-fold and earlier-life return error 8.8-fold in the new parent. Neither model missed a single simulated movement among 1,152 branches, including 234 blocked attempts. These are one-step tests under real histories, common uniform looks and supplied motion. A dream has to maintain its own history. The native G1 monitor was actually 1.71% worse at the end (0.001628 against 0.001601). Its latent coordinates are learned separately, so I give the shared physical and outcome measurements more weight. [Full AP1 report](../20261227_ap1_shared/RESULTS.md) · [Combined figure](../20261227_ap1_shared/comparison.png)

## 5. What happened to the eye

Both runs used an average 40% mixture of learned looks over the full 25.6M observations. The schedules were different. The new eye passed at checkpoints 1, 2 and 5, reached 54.5% geometric zombie coverage under the 80% mixture versus about 16.7% uniform, then its incumbent failed the visual guard at checkpoint 6. Subsequent candidates kept learning without regaining qualification. The final one improved on changed rewards and deaths but its visual score was −0.00063 [−0.00157, +0.00020]. Serving reverted to uniform. Both logged 24,780 eye updates. A late inconclusive result did not mean that the head stopped learning.

The final withheld eye still helped one-step reward and continuation likelihood on selected health losses (+0.071 nats) and endings (+0.157). On uniformly timed moments the gain was only +0.00032 [−0.00153, +0.00240]. Removing Mamba's external read while generating the eye signal changed its top location on zero of 256 ordinary moments. The memory can matter to the outcome without being what tells the current eye where to look. The held-out outcome gain cannot override the visual guard. [Trace](../20261227_ap1_shared/sight.png) · [Shadow tests](../20261227_ap1_shared/standby_10_32.json)

## 6. Why two motor states, and whether to keep them

The pilot has **one set of learned starting tokens and one stack of weights**. It makes two sets of activations in one packed pass. The preliminary state sees coarse input and earlier evidence, the second sees the sharper input and corrected belief. An early state plus a zero-initialized projection of the second becomes the decision. This was efficient to batch. It let a fresh second interpretation act as a correction. The second activation did not inherit the first state.

Our past evidence did not decide whether that arrangement is best. The small carried-state study lost 0.0328 nats on 549 demonstrations. The much larger one-token study improved discounted return by 0.306 [0.136, 0.485] over after-only across 640 games, a 6.6% relative gain. That compared a provisional shortcut plus a separate computation to after-only. It never compared fresh versus carried full token sets. Its 1.81M first-command examples and eight predicted horizons differ from the new pilot. [What was actually tested](../20261226_motor_and_eye/PRIOR.md)

I continued AP1's actual optimizer, streams, memory, gaze training and ordinary losses for 1,250 updates of 16 × 64. Eight independently optimized policies observed eight streams and each received 423,663 voluntary demonstration targets. They share one further-trained world. No imitation gradient can train the world. This is the newer eight-token, one-command test, not the one-token, eight-horizon proposal. The first allocation did not fit the GPU. Restarting from the clean parent with four microbatches preserved the 16-stream update. All eight actor weights, optimizers and private temporal histories restored. The nine-token-only visual shortcut failed trained mixed-precision checks, so I used full physical recomputation and the trained mask. After that 9,216 replayed decisions passed the exact checks. [Handoff and numerical evidence](../20261227_aw1_refinement/RESULTS.md)

| Primary policy | Held-out action loss | Sampled action agreement | Mean real reward | Motor time per 64-step forward and backward |
|---|---:|---:|---:|---:|
| Original packed 8 + 8 | 1.3448 | 55.60% | 9.65 | 63 ms |
| Carry 8 + 8 with original shortcut | 1.3611 | 55.26% | 8.92 | 101 ms |
| Split 4 then 4, final state decides | 1.3536 | 55.36% | 9.68 | 55 ms |
| After only, 8 layers | 1.3637 | 55.12% | 9.59 | 55 ms |

On 47,112 decisions the split beat waiting until after the crop by 0.0101 nats, with a small disadvantage versus the packed control. In 256 fresh starts each, split minus packed was +0.030 [−0.495, +0.554]. Carry minus packed was −0.736 [−1.252, −0.221]. Real play ended at first death or 256 actions. The original symbolic teacher earned 18.29 with no extra random commands, 16.33 at 10%, 12.92 at 25%, versus 1.52 random. The earlier 10.72 and 4.97 references use discounting and other action and environment tapes. I independently recovered their original 320-start scores. The old 10.724 discounted was 12.605 undiscounted. The first 320 games of the earlier revision experiment scored 4.907 discounted and 5.603 undiscounted. There is no direct head-to-head with those older policies on these fresh starts.

Matching reward can conceal different skill. The packed, carry, split and after-only learners made a stone pickaxe in 57, 35, 61 and 78 of their 256 games respectively. None collected a diamond. Carry lost ground on stone collection and stone swords but woke more often. In the shared world after the continuation, late reward forecasts improved another 0.00063 [0.00027, 0.00099] nats and continuation loss moved by +0.00003 [−0.00006, +0.00013]. These are changes under further world training, which had no policy gradient. [Task counts](../20261227_aw1_refinement/main4_achievements_256.json) · [World drift](../20261227_aw1_refinement/main4_drift_outcomes.json)

The control that read the updated carried state directly achieved 1.3443 nats, effectively level with packed on imitation. Forcing the early shortcut onto the split version was worse at 1.3946. Before-only managed 1.3550. It remains possible that an important benefit of the split is how the first computation prepares the rest, independent of the new pixels. The four extra variants were assessed offline only. [All 28 pairs, simultaneous intervals within metric](../20261227_aw1_refinement/main4_decide_allpairs_144.json)

Holding the trained split actor fixed, making the second pass start anew cost 0.492 nats. Keeping just the first provisional vector while resetting the other seven cost 0.0067. Resetting just the first cost 0.489. That is strong dependence on a carried state where the model has learned to use one. It does not establish that a separately trained one-token controller would do as well. Turning off direct motor memory cost the split policy 0.133 nats on all decisions, and 0.326 on 2,012 cases where the instructor's favorite command changed under truncated history. These are recorded histories, not a live denial test. [Controller responses](../20261227_aw1_refinement/main4_routes_48.json)

## 7. Does intention make the eye useful?

The original training program collects the look tape before computing the motor states. There was no current motor plan available to that earlier selector. To test the other order I explicitly ran the preliminary computation before acquiring the real patch and updated the decision after it. The main AW1 fit retained the parent's predictive teacher. I trained the additional selectors separately on TRAIN replays. The sequence was genuinely closed during play. I did not jointly train a motor and eye through their own successive choices.

- Across **474** held-out Craftax moments and **49** possible locations, reducing each crop to the same periphery-level information at the same address changed the chosen command only 0.43–0.61% across the four main policies. No clear likelihood benefit from sharpness. The before-only negative control was invariant.
- For the carried learner, 17.14% of provisional decisions changed on the separate persistent exam. On the 474-moment panel, even the hindsight best location's 0.0388-nat advantage over uniform included just 0.0012 [−0.0010, 0.0030] nats from sharpness at that location. The degraded crop still carries where it came from and what was there at coarse resolution. These results distinguish a useful second computation from a need for extra detail.
- Exchanging the motor message on those recordings changed the leading location in 87% of cases with the deployed selector. All eight vectors, its first alone, the provisional command distribution and the combination with belief failed to establish a clear advantage over controls.
- In actual play, exchanging the message between pairs of games changed 36,728 of 41,502 eligible sampled fixations (88.5%). **Correct intent 8.67, unrelated intent 9.06**, difference −0.39 [−0.85, +0.06]. Image-only guidance earned 9.04, prior belief 8.94, the unserved predictive candidate after AW1 8.97 and the original uniform fallback 8.92. No clear gain from the correct message. [Matched live results](../20261227_aw1_refinement/main4_feedback_256_live.json) · [The matched exchange](../20261227_aw1_refinement/main4_exchange_256.json)

Real movement preparation can affect which visual properties people inspect, and preparatory activity can predict later movement even when the activity is organized differently. Neither finding specifies separate token banks or guarantees that raw preparatory activity helps an observer. [Bekkering & Neggers](https://pubmed.ncbi.nlm.nih.gov/12137141/) · [Elsayed et al.](https://www.nature.com/articles/ncomms13239)

## 8. The earlier maze evidence and Claude's continuation

The original maze eye learns about a changed request late, through the belief. The motor has it immediately. A decoder could recover the request from all eight provisional vectors 71.5% of the time in the natural-switch assay, versus 60.3% from the first alone. A correct request to the eye was worth +0.0040 nats of imitation likelihood. Exchanging just the first provisional vector yielded −0.00002, unresolved. Even having each location attend to all eight gave no clear gain. In 107 natural changes the second calculation changed 34.75% of commands. Blurring the crop at the same address changed only 0.24%. Most of the measured reaction to the new input came through updating the belief. In 24 actual 1,000-step mazes each, image plus goal, image plus goal and belief, and image plus goal and motor each earned **13 total rewards**. Uniform got 8. The scripted reference got 344. The behavior test is weak at this performance level. [Full study and controls](../20261226_motor_and_eye/RESULTS.md)

The separate same-history control on 386 pairs got both commands right 17 times, 18 with the right memory supplied and 19 with attention directed to it. Better retrieval alone could not fix that policy. Claude's later unchanged training was encouraging. At 10,000 updates a foreign memory cost 5.5 [1.8, 8.9] points on 9,591 teacher-sensitive decisions, up from 1.9 but below the 10-point goal. Previously rewarded hidden targets drove much of it. Both commands correct under different requests rose from 5.0% to 15.3% on a different 2,617-pair panel. These two pair sets must not be combined. [Earlier comparison](../20261226_memory_review/RESULTS.md) · [Claude's continuation](../20261225_grown_together/RESULTS.md#another-fifth-the-mazes-is-time-all-it-needs)

## Limits

All live comparisons use one completed fit. Confidence intervals quantify differences across games or matched groups conditional on these weights. They cannot settle equivalence or variation across training seeds. The extra historical games with the new policies, live memory denials, full post-AW1 picture panel, crossed published-eye histories and additional optimization benchmarks were deferred when compute was limited. Proposed changes to batching the full monitor, packing the two belief passes and retaining selected backward activations have partial processor checks only. They are not counted as delivered speed gains. [Monitor plan](../20261227_monitor_cost/PLAN.md) · [Training proposals](../20261227_monitor_cost/COMPUTE.md)

The main AP1 monitor, 144-world evaluations, motion forks, real policies, held-out direct-read interventions and live eye controls did finish. Nothing in this evidence licenses changing the canonical package or claiming a published Memory Maze score.
