# Phase 3 audit • The old rule survives the new memory

19 December 2026 · AP1 world 1 · Independent post-hoc examination of [5b210197](../20261218_memory_in_belief/RESULTS.md), one fine-tune and one seed

**The cross-life task fails at both selection and use.** The trained system rarely retrieves the relevant older transition, and supplying it does not change the rule the world applies. On drinking, a controlled intervention isolates the current S4D input as a powerful source of the quantity the decoder draws. Escalating retrieval alone is a poor next experiment. There is also a material difference between the sleep result of the reader alone and the deployed combination.

![Rule conflict and causal probes](counter.png)

[Plan](PLAN.md) · [Methods and limitations](METHODS.md) · [Saved-output analysis](saved.json) · [Consistency checks](verified.json)

## 1. Split the 752 questions by whether the old answer is wrong

The 752 cases are valid opportunities for earlier evidence to reduce uncertainty. For 244, the realized answer happens to be consistent with the game's standard yield after clipping. In these cases a model with no information about the new rule can be correct.

| Matched physical draws | All 3,008 | 976 standard-compatible | 2,032 conflicting |
|---|---:|---:|---:|
| Original AP1 beliefs + old four-store blend | 566 | 560 | 6 |
| Original AP1 beliefs + trained spatial reader | 553 | 547 | 6 |
| Tuned belief, transition read off | 491 | 481 | 10 |
| Tuned belief, transition read on | 492 | 481 | 11 |
| Correct earlier transition forced | 492 | 482 | 10 |

**481 of the 492 correct natural predictions (97.8%) occurred where the old rule also gives the answer.** Conflict accuracy is 0.54%. The aggregate drop of 2.03 points versus AP1 beliefs with the same spatial reader breaks down as −6.76 points [−9.81, −4.01] on compatible cases and +0.25 [−0.05, +0.58] on conflicts. The fine-tune lost competence where the old rule worked, with essentially no compensating transfer.

Of the 508 conflicts, 281 were drinks. The model drew the standard increase on 93.24% of drink draws. It left the counter unchanged on 77.74% of the 201 cow conflicts and 92.31% of 26 plant conflicts. The latter two may include failure to predict that an interaction succeeds. The strong local control below concerns drinking specifically.

All reported aggregate accuracies reproduce. A separate counting detail matters. The original 0.27% focus-change figure includes 1,498 questions lacking a focus, assigned the first map cell as a placeholder. Restricting to the 1,330 questions with an actual focus gives 0.113%. A changed prediction is also different from a gained correct answer. Original forced and ordinary reads differ on 14 of the 3,008 counter draws, but get the same number right.

## 2. What did the reader actually learn?

[Age and outcome replay](readings.json) · [Paired replay inputs for the statistics](replay.npz)

The [original shuffle](../20261218_memory_in_belief/evaluate.py#L183-L193) can expose future values under a past address. Our replacement permutes only entries available at the time. The original age diagnostic counted extra passes over world 216 while testing its forced read. Its four-world sample has 20,050 unique observations rather than 41,265. Recounting the four once gives 98.50% lag-five mass for the final head. The pattern holds over all 96 worlds.

| Mean mass over 482,193 observation steps | Empty | Earlier life | Newest, five steps old in the current life |
|---|---:|---:|---:|
| Softmax 1 | 99.438% | 0.474% | 0.001% |
| Softmax 2 | 99.992% | 0.006% | <0.001% |
| Ordered 1 | 93.565% | 0.740% | 3.636% |
| Ordered 2 | 0.120% | 2.608% | **97.263%** |

At the 752 question times the fourth head gives 99.9987% to age five. Across those questions the **maximum** mass on the *designated* correct source over any query/head is only 0.286%. The original force policy would give at least 97.97% on each head across the entire panel. The quoted 99.6% minimum is from one world. No failure to get the supplied input explains the result.

On 480,000 next-outcome forecasts, joint reward/continuation log score on minus off was +.000017 [−.000014, +.000049] nats per step. On minus a fourth-head-only copy of the latest eligible transition was −.000003 [−.000020, +.000015]. There are detectable small effects. On minus a causal rotation of the eligible content is +.000046 [+.000017, +.000075], and on minus earlier lives denied is +.000050 [+.000031, +.000069]. On nonzero reward steps excluding deaths, reward log score on minus off is −.00191 [−.00247, −.00139]. At the 752 interactions the small joint score gain over off (+.00410) vanishes against latest alone (−.00018 [−.00046, +.00008]). These are descriptive comparisons on a single trained model, with no adjustment for the multiple secondary endpoints. The data support a weak dependence on input history but no convincing selective long-horizon advantage.

The [causal counter replay](causal.json) reproduced all 3,008 factual 16-channel counter predictions bit for bit. The read got 492 right. Denying all earlier lives gave 490, the legal rotation gave 490 and keeping only the fourth head on the newest eligible transition gave 493. On the 2,032 conflicts the counts were 11, 10, 10 and 11. Replacing the original leaky shuffle therefore leaves the central negative result intact. These comparisons control the whole causal history of beliefs, not just their final vector.

### What the empty answer hides

[Checkpoints 600, 1,200 and 1,800](binding.json) · [Cue interventions](specific.json)

Count **all** individually identifying earlier-life occasions of the required type. At update 1,800 the second softmax head allocates them about 0.0000073% on average. Conditional on taking a nonempty answer, the same scores allocate them 4.78%, up from 3.62% at 600. Their uniform share is 0.53%. The median log odds of all nonempty answers against blank fell from −14.1 to −23.8. Softmax 1 ended at −35.3. Thus the rankings and the total mass can develop in opposite directions.

Drink explains almost all of the promising conditional ranking. Without blank, an informative earlier event ranks first in head 2 for 91/384 drink requests, 1/320 cows and 0/48 plants. A separate recomputation of the conditional drink mass gives 9.22% at the requested time vs 8.22% using the state seven steps earlier and 6.52% with an older DO cue on the same eligible archive. Current minus seven steps gives +1.00 points [0.52, 1.55]. The difference is small compared with the preference already present in the earlier query. Uniform choice among earlier DO transitions would give 4.46%. The request at the percept token precedes the actual command. One cannot infer reliable fact selection from these ranks.

Blank saturation is real on these questions. It does not imply a mathematically permanent lock. Shared weights can still change on other examples. Eliminating the null only from an arithmetic normalization is not an evaluation of a trained replacement.

## 3. Why forcing the correct source is insufficient

[Supplied-source scores](payload.json) · [Weights](geometry.json) · [Intervention summary](delivery.json) · [Forecasts](delivery.npz)

A separate readout got the correct earlier event and counter type. From the full pair of coarse observations, the two nonlinear fits recovered its visible increment 95.1% of the time. From the concatenated V channels they reached 48.5%, after the trained output map 15.4%, and from the most active head's values 18.3%. Linear readouts were 100%, 37.1%, 20.9% and 17.6% respectively. The product of the two learned matrices in the all-head supply condition has 90% of its squared singular energy in 11 directions. Probe accuracy is conditional on the decoder, training set, scale and representation width. It does not establish that a fact is gone.

On the specified 128 cases, forcing an earlier transition changed the incoming mid-stack stream by a median 2.67% of its norm and the resulting prior by 0.69%. Altering just the earlier post-event counter after forcing changed the next prior by about 0.39%. A change of similar size remained eight steps later with subsequent reads denied. This establishes perturbation, not meaningful retention. Forcing the correct versus the counter-edited event changed zero decisions on the 384 independent draws. There were small numeric differences across GPU executions. See [methods](METHODS.md) for the pairing procedure and the one-draw discrepancy versus archived forcing.

A single target-directed change to the current belief at the radius actually obtained by memory moved accuracy on the three held draws from 12.24% to 13.54%. At 10% of the belief norm this reached 15.62%. Separate the 100 conflicting cases and this apparent gain disappears. Their baseline was 2/300, the matched perturbation 2/300 and the 10% perturbation 1/300. Improvements were concentrated in the 28 compatible cases.

### A more direct test of which signal controls the counter

[Protocol](local.md) · [Numbers](local.json) · [Saved outputs](local.npz)

On all 71 drink conflicts in those cases, use two noise samples to adjust only the prior activation toward the true next counter and judge on two different draws. Separately, change only the recent coarse counter inputs to construct different S4D states or temporal attention histories. The comparison uses the exact same held draws and frozen weights.

| Intervention | Correct next digit out of 142 |
|---|---:|
| Factual forecast | 1 |
| Target-directed prior change capped at 10% | 0 |
| Target-directed prior change capped at 50% | 2 |
| Replace recent visual tokens in temporal attention only | 1 |
| Replace earlier record inputs in the temporal cache only | 1 |
| Replace just the **current** S4D counter record | **126** |
| Replace both histories and current record | 124 |
| Donor readings with the factual digits | 1 |
| Deliberately wrong prior count | 0 |

For example, for an actual count of 3 and a true increment of 3, the desired next display is 6. The diagnostic puts the equivalent of 5 in the local record. Adding the original game's usual 1 now yields 6. The deliberately wrong control uses 4 instead and predicts 5 under that rule. Across all four draws this latter control lands exactly one below the desired answer 94.4% of the time. The record-only benefit survives removing the eight cases with a recent glimpse of the counter.

This is not a way to solve the task. It fabricates the state using the desired answer. It shows that the frozen world can render the digit and takes its direction strongly from the local record. Even giving the global belief intervention the answer and far more amplitude than the learned read produced barely helped on these drink questions. Local gradient tests cannot prove all possible beliefs ineffective. The record is carrying useful information about the current state. What is missing is reliable conditioning of the transition on a changing law.

## 4. Exposure and sleep

[Replayed training schedule](exposure.json) · [Sleep contrasts](saved.json)

All 181 logged stream assignments and frame counts reproduced. Among 921,600 new steps, 1,464 were strict cross-life opportunities and only 946 contradicted standard Classic. Just 24 such conflicts appeared in the first 100 updates, 66 by 240. Of the 946, 703 had a direct ordinary flow target within the current backpropagation window. The remaining cases include shortcut bootstrap or boundary examples. This is sparse but does not identify why the read closed.

The world reader trained on a wider **sampling pool**, not every individual observation. Its optimizer saw 21,600 sampled frames, 204 sleep onsets and 24 strict nonstandard outcomes. Mamba received the ordinary AP1 objective on the full training schedule. The original [resource intervention](../20261218_request_audit/RESULTS.md) found zero near-term reward or continuation differences after changing the delivered amount in 1,446 paired interactions across the earlier fit/test panels. It was a different diagnostic on a partly overlapping corpus.

| Belief and world read | Sleep-onset MSE, 381 cases |
|---|---:|
| Original belief, no place read | .00972 |
| Original belief, four-store reference | .00913 |
| Original belief, starting mixed reader | .03497 |
| Original belief, resulting reader | .02551 |
| Continued belief, no place read | .01745 |
| Continued belief, resulting reader | **.04085** |
| Continued belief with Mamba read off, resulting reader | .04091 |

The 27% reduction holds with the original belief fixed. The combined system vs its starting combination is **+.00588** [−.00015, +.01193]. There is no demonstrated end-to-end improvement. The excess cost of the resulting reader grows by .00762 [.00256, .01299] with the new belief versus the original, after accounting for the two empty-read baselines. Removing discovery world 273's onset does not reverse this conclusion. Terrain after change is 76.91% vs 77.52% at the start (−0.61 points [−1.91, +0.69]). Ordinary terrain accuracy improves by 0.35 points [0.13, 0.61].

These contrasts isolate the effects of swapping the fitted modules at inference. Suppressing memory at evaluation cannot undo its influence during training. No matched no-memory continuation exists, so the learning history cannot be attributed uniquely to extra updates, architecture, streams or data.

## 5. Decision for discussion

**Do not extend this run as the next test.** There is no proof that the closed heads can never change. The problem is that even perfect source selection at the current weights fails the changed-law test. Removing the null would also force retrieval in cases with nothing useful to retrieve.

Before another broad run, check whether a trainable physical predictor learns to use the result of a supplied **real earlier transition**, with current observation and action fixed and one normally trained belief path. Unfreeze the physical consumer for this diagnostic. Use source labels solely to choose a diagnostic example. Give the network no simulator law or digit, judge it on worlds reserved before training, and compare to replacing the informative historical evidence with incompatible or irrelevant evidence. Keep everyday prediction, sleep, standard increments, false changes and rare outcomes as safeguards. Require the model to use the evidence, not merely improve under more updates. A strong result permits moving on to retrieval learning. Failure requires distinguishing the representation delivered to Mamba from the mapping of belief into the world.

The three yields are stable properties of one world. Inference of a small world context could solve that task without reinstating a specific episode. [Zintgraf et al.](https://www.jmlr.org/papers/v22/21-0657.html) motivate distinguishing task inference from the environment state. [Ritter et al.](https://proceedings.mlr.press/v80/ritter18a) study a related but distinct setting in which previously encountered contexts recur. A positive result with one kind of evidence would not settle the other. Do not require the eye to fix an absent retrieval signal here. The relevant earlier digits are already legible in peripheral observations.
