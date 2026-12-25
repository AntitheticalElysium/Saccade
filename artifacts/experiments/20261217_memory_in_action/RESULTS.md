# Memory in action

17 December · Frozen Craftax Classic AP1 world 1, ckpt_10 · Research only

**For AW1, keep the movement forecast and test using it to address the next read. Keep the extra path from the place stores to the motor policy experimental.** Memory helped when considering particular routes. Free play gave a different result. The biggest reliable improvement inside AP1 came from asking which viewpoint contains an update to an already familiar place.

[Mechanisms and controls](MECHANISMS.md) · [Study record and amendments](PLAN.md) · [Literature](SOURCES.md) · [Reproduction](REPRODUCE.md) · [Paired outcomes](paired.npz) · [Independent arithmetic checks](verified.json)

```text
                                    ACTUAL OBSERVATIONS
             current view, sharp glimpse, belief, record and previous actions
                                        │
                   ┌────────────────────┴─────────────────────┐
                   │                                          │
    Choose the next motor command                 Score a proposed sequence
    with eight learned horizon tokens            with private recurrent state
                   │                                          │
    Predict future displacement                  Predict each attempted movement
    and use it to aim a second read              and shift the following read
                   │                                          │
    Play from actual resets                      Try the alternatives in the game
    320 full trials + 320 early repeats          3,027 starts, 16 tapes per offer

    Movement-guided reads help                   Movement matters on blocked paths
    Extra stores give no reward win             Store benefit depends on the task

                    Both can access the same four spatial stores
                 The world's own use of them is tested separately
```

No changes to the production model or checkpoint. The new heads learn from observations on a frozen backbone. The imitation policies learned from demonstrated actions. The sequence scorers learned to predict return. Read “visible” as a strong reference with full current perceptual inputs, spatially addressable current tokens, the acquired gaze, action history, S4D record and corrected Mamba belief. It already has history. The intervention adds spatially indexed historical content to the policy. The world's four stores continued to advance for every live arm.

## 1. What actually earned reward in the game?

The primary policies imitate expert commands. Each sees the real next observation after it acts. Every motor action is available. No goal, command plan, map label or later observation is supplied. The motor network has eight output tokens for the next eight actions. Only its first action is sampled in live play, then the agent observes again. A movement forecast learned from the same demonstration predicts relative displacement at each horizon. We can train it as an auxiliary loss only, or let that prediction rotate the second attention query over the sensory field. The second read can then consult a different location at each horizon. It never tells the model where a particular object or goal is.

The comparison uses 320 real resets through death or step 256. A second disjoint panel of 320 real resets tests the early 64-command effect after it appeared in the original comparison. Both use the published AP1 eye after the common first look. The action probabilities are the mean of three separately trained readouts. Return is discounted at .997 per step. It includes the terminal reward.

| How the movement forecast enters | Extra spatial history for the actor | Return through 256 | First 64 | Independent first 64 |
|---|---|---:|---:|---:|
| Auxiliary target only | No | 10.276 | 7.125 | 7.159 |
| Auxiliary target only | Yes | 10.259 | 7.066 | 7.034 |
| Guides the second query | No | **10.724** | **7.600** | **7.481** |
| Guides the second query | Yes | 10.463 | 7.365 | 7.240 |

**Why the matched control matters.** Selecting on validation imitation chose different routes for the reference and the memory arm. Those policies earned 10.724 and 10.259, a difference of −.465 [−.816, −.134]. Reporting that as a cost of memory alone would conflate two changes. The additional controls complete the two-by-two test, with unchanged data, weights for the original two policies, keys and gaze procedure.

- Holding the motion pathway fixed, the memory differences were −.017 [−.355, +.317] and −.261 [−.581, +.065]. Their paired average was −.139 [−.383, +.087]. In the independent early panel that average was −.183 [−.372, −.003]. The latter is a marginal exploratory result. I see no positive reason to make this additional motor input mandatory.
- With the sensory input held fixed, **training a movement-guided read added .326 [.109, .535]** on average. The first 64 gains were .387 [.209, .567] and .265 [.074, .460] on the two sets of starts. This is a result for these fitted ensembles and one world seed.
- The store policies attempted 6.59 fewer movement commands on average, achieved 4.82 fewer displacements and visited 3.63 fewer distinct positions. Death frequency barely changed. The movement-guided policies earned about .35 additional large positive rewards. These are behavioral correlates. We did not manipulate movement rate directly.
- **The memory head genuinely used its input.** The same auxiliary-only policy earned 10.038 when its extra read was withheld and 9.707 when spatial locations were reflected. Intact versus withheld was +.221 [−.060, +.523]. Intact versus misplaced was +.552 [.246, .838]. Learned reliance on an input does not establish an advantage over a model trained to operate without it.

The imitation inversion matters for selecting AW1. For the auxiliary-only pair, adding the stores improved per-fit expert accuracy from 61.09% to 61.50% and reduced first-action negative log likelihood by .00633 [.00304, .00986]. Yet live reward was nearly unchanged. On the 37,446 expert first actions, the three-fit ensemble with the highest accuracy was the auxiliary-only store model at 63.43%. The highest-return policy scored 63.22% on that same test. The imitation panel has 297,628 expert targets across the eight horizons. Each label is masked separately. [Selection](motor_lock.json) · [All ten original imitation heads](imitation.json) · [Raw play](policy.json) · [Matched control](autonomy.json) · [Crossed trial](factorial.json)

### How much depends on shifting the query during live play?

With the two movement-guided ensembles kept fixed, replace the applied spatial rotation with the identity on the second 320 games. All 29 unmodified trajectory arrays matched on a fresh first group. Up to the first divergence the chance distributions over commands changed by about .026 in total variation without stores and .027 with them. An actual command changed at least once in 87.5% and 88.8% of games respectively. Unchanged prefixes matched exactly in fixation and reward.

Using the displacement prediction during play added .091 [−.111, +.302] without stores and .101 [−.124, +.320] with them. The paired average was **+.096 [−.049, +.239]**. The remaining difference from the models trained without steering their read was +.169 [−.028, +.365]. The training comparison has a repeatable positive direction but neither part alone has a resolved effect on reward. The pathway demonstrably changes behavior. This intervention does not establish that the online shift alone explains the original gain. It tests the new motor readout's own forecast, distinct from the separate AP1 movement-head work and from enforcing motion consistency in a denoiser. [Execution intervention](use.json)

## 2. When can spatial recall improve a decision?

We gave a separate head eight possible command sequences, then executed every sequence with 16 shared simulator tapes. It cannot see any alternative's actual outcome while deciding. Each variant sees the same observations. Choices are made by three separate fits and averaged after execution. The motor experiment above has no offered alternatives. Its units and training objective differ.

| Training / evaluation | Visible | With stores | Paired gain and 95% interval |
|---|---:|---:|---:|
| Matched forecast, eight trained routes | .2834 | .2970 | +.0137 [.0093, .0180] |
| Same fits, unseen five-command routes | .2193 | .2317 | +.0124 [.0083, .0167] |
| Same fits, unseen seven-command routes | .2481 | .2730 | +.0249 [.0187, .0314] |
| Free proposals, five commands | .3621 | .3635 | +.0014 [−.0020, .0045] |
| Free proposals, seven commands | .4363 | .4381 | +.0019 [−.0021, .0061] |
| Same free fits, seven commands proposed sequentially | .5055 | .5056 | +.0001 [−.0045, .0051] |

The first three rows use the supplementary exactly matched forecast architecture. Their references differ very slightly from the original calibration winners. In the training library the agent always moved four times and interacted. New five-command and seven-command strings come from TRAIN demonstrations and preserve a terminal interaction. The free-proposal tests remove both restrictions. **The preregistered free-proposal comparison failed to establish improvement at either horizon.** We did not start the separate receding-horizon experiment. [Matched](strong.json) · [Free](free.json) · [Different proposal policies](sequences.json)

Two causes can be distinguished.

**Predicting achieved movement makes transfer possible.** On the unseen seven-command routes, assuming every movement succeeds earned .211. With conditional movement the same form of storage supported .273. The same trained network lost .068 when its predicted shifts were replaced by the nominal command shifts at inference. Deleting just the offscreen part lost .0158. The advantage on unfamiliar short routes depended more on evidence within the screen.

![A blocked movement changes which stored observation the policy consults](query.png)

**The candidate paths change how much earlier places matter.** In the structured seven-command panel, 78.9% of starts offered at least one nominal interaction beyond the initial view, averaging over tapes. In the independently sampled free panel it was 21.5%. Holding the free-trained judges fixed and returning to structured seven-step offers restored a memory advantage of +.0257 [.0204, .0312]. In both tests the judges had been trained only on five steps. This makes a blanket claim that the reader cannot learn the longer retrieval implausible. The panels also differ in reward density, command identities and timing. [Crossed scorers and reach](reach.json)

## 3. A more promising motor idea

Predicting each later action independently can break the relationship among actions. I kept the first distribution of the frozen sight-only imitation head fixed and trained a small recurrent predictor for the later commands from actual demonstrations. It only receives earlier proposed commands and the original per-horizon forecasts when it generates options. On 223,319 held-out expert labels the conditional log loss fell from 1.768 to 1.547 when the actual earlier commands were available. In the real-game test the proposals were sampled without teacher forcing.

| Seven-command proposals | Randomly take an offer, expectation | Visible scorer | Store scorer |
|---|---:|---:|---:|
| Independent per horizon | .2266 | .4363 | .4381 |
| Conditional on earlier commands | .2941 | .5055 | .5056 |
| Same actions as conditional, shuffled between offers | .2580 | .4643 | .4677 |

Every initial action and its first-step reward matched. Shuffling preserved the command counts at every time in each set of eight. The store scorer gained .0675 [.0554, .0793] over independent commands, and .0379 [.0261, .0493] over shuffled commands. The visible scorer gained slightly more. Even random selection gained .0675 from conditioning. **Most of this progress was available in the proposals themselves.**

A caution for AW1 is that the first action did not independently earn more. With the memory scorer, the first reward changed by −.0021 [−.0050, +.0006]. The chosen first command changed on 26% of decisions. Forcing both to select from the same available follow-throughs conditional on that first command favored the selector paired with its own continuation family. This result supports learning coherent action sequences and measuring what is executed. It cannot justify blindly committing to seven commands. [Validation](seq_valid.json) · [Held-out likelihood](seq_dev.json) · [Choice and continuation controls](starting.json)

## 4. Does any benefit survive without simulator branches for training?

Yes, with limits. I trained the same forecast reader on **85,819 ordinary TRAIN windows**, only the actual five actions, rewards and measured movements. No simulator branch labels or terrain targets. A window may include exploration actions. The difference between this test and branch training includes supervision density, number of distinct starts, the loss and the action distribution. It is a feasibility check for learning from experience. All option tests still use real counterfactual simulator execution for grading.

| Graded on held-out games | Visible | With stores | Paired change |
|---|---:|---:|---:|
| Recorded five-step total reward MSE, lower is better | .07932 | .07821 | −.00112 [−.00204, −.00020] |
| Five free commands | .3395 | .3449 | +.0054 [.0009, .0101] |
| Seven free commands | .4074 | .4147 | +.0073 [.0022, .0124] |
| Seven conditional free commands | .4741 | .4817 | +.0076 [.0020, .0131] |
| Unseen structured seven-command routes | .2122 | .2392 | +.0270 [.0201, .0334] |

On the structured seven-command test, withholding offscreen evidence from this same scorer cost .0177 [.0126, .0228]. With the conditional free proposals the corresponding difference was −.0004 [−.0039, .0031]. Withholding *all* extra store input there cost .0020 [−.0027, .0067]. The small advantage of training with stores does not establish that offscreen retrieval supplied it. The branch-trained visible model was still ahead of the ordinary-training store model by .0238 [.0164, .0311] on those proposals. [Ordinary training](natural.json) · [Input removals](removal.json) · [Sequential proposals](correlation.json)

## 5. AP1's strongest actionable result

The existing world's own route found the right physical cell but sometimes chose a viewpoint that had never seen its updated state. In 135 such cells changing only the donor raised terrain accuracy from 21.9% to 86.3%. The learned time-and-place score uses ordinary return observations for supervision. It has two inputs, the existing spatial agreement and log elapsed time, with no sign constraints. It converged to an almost entirely temporal preference among observations already matched by place.

- On 596 deliberately selected returns, drawing accuracy rose from 68.7% to **85.2%** with identical weights, earlier history and noise. Applying the rule throughout earlier context, affecting future writes too, preserved 85.2%.
- On 2,790 ordinary S1 requests from **128 different DEV games**, 115 of those returns appeared in 23 games. They improved from 71.7% to **93.5%** [gain 11.0–30.8 points]. Other stable returns did not measurably change. Across 169,033 clear terrain cells, the absolute gain was only .0145 percentage points. There was no gain in creature recognition.
- A direct uncompressed latest write reached 89.9% on the targeted comparison. The remaining gap merits attention but is smaller than the retrieval problem. The older compression designs showed little reason to replace AP1's four stores at this scale.

This warrants a narrow test of learned temporal evidence in AP1, with one change at a time. The work used replayed real histories, known sensed poses and a frozen terrain reader. Neither autonomous dream improvement nor a better agent from this routing change has been demonstrated. [Full diagnosis and sources](MECHANISMS.md) · [Ordinary requests](ordinary.json)

## 6. Memory for actions and consequences

Mamba tracked which of several past outcomes had paid despite their sharing one action symbol. Withholding the corresponding versus an unrelated earlier +1 changed the native large-reward prediction by +13.7 points across 2,653 successful repeats. The effect was strong for drinking and weak for wood. A contrast probe reading the difference between two edited states scored 96.5%. A separate diagnostic trained only on intact states, given one history at a time, scored 54.6% on the same balanced group. That distinction is critical when discussing what the agent actually knows how to use. The fitted option scorer barely responded to the identity of the removed reward, and an edited history does not instruct it to expect a new payoff rule. [Specificity, checks and interpretation](MECHANISMS.md)

## Scope and reproducibility

One AP1 world, 1,400 TRAIN games for fitting, 240 other TRAIN games for calibration and 1,009 DEV games. No FINAL data. Unless specified, 95% paired intervals resample by game, conditional on these seeds and tapes. They do not measure world-training uncertainty. DEV has been repeatedly inspected and the later tests are exploratory. Simulation supplies outputs only for evaluation and the explicitly identified branch-supervised heads. The experiment includes no changes in the canonical world, no new world training, and no launch of AW1 or AL1.

Causal controls included changing future observations, poses, actions and rewards. All packed inputs other than store values were unchanged. Of the store entries .1214% differed, with relative RMS .0000145 and maximum difference .0625 at values around 67.4. Across 191 prefix decisions and three fits there were zero changes of the top action or offer in each of three heads. This check concerns scores and argmax, not exact floating-point identity. Streaming and packed action distributions differed in mean total variation by .0021 for the selected store actor, including separately seeded context. The repeated live smoke trajectory matched exactly. The fresh first group used for the final intervention reproduced all 29 saved arrays exactly. [Precision](independence.json) · [Streaming comparison](live_parity.json)

[Procedure](REPRODUCE.md) · [Compact paired outcomes](paired.npz) · [Verification](verified.json) · [Scientific background](SOURCES.md)
