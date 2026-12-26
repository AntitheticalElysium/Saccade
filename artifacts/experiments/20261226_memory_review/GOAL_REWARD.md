# Does the world know when a touch should pay?

The original held-out maze loss on 843 positive steps was higher for the new model. It improved on the roughly 99% of transitions with no reward. The two models were exposed to different tasks. A fair test of recognizing *which* touch should pay must fix the physical encounter and change the instruction. This is an exploratory check on the closed 5,000-update models, after observing the ordinary reward results. No policy or predictor is fitted.

For all 96 DEV mazes, replay from reset with identical recorded bodies, actions, views and looks, first under the original recorded goal and then two new valid instruction streams. Draw goals by the training rule, with independent seeds on the first stream and a different initial choice on the second stream. All changes occur only at actual rewards. Recompute the correct reward and belief for each history. A contact-only simulation can disagree with the game at reset. Use actual awards for the original stream, compare them to the native predictions, report disagreements, and exclude the two anomalous DEV games from primary goal switches.

Measure native alignment, complete log loss on original and redrawn goals, scores on positive and negative events, and costs on contacts with the wrong object. At a fixed contact where the two redraws disagree whether to pay, compare the probability of a +1 reward in the correct versus other instruction. Average over replay pairs, grouping by maze, separately when all rewards preceding the choice agree and when no reward differed in at least 64 steps. Also report the change in log odds and discrimination using the two bins. A pair with only the initial requested goal different until its first discriminating reward is especially clean. A difference between the two trained models is evidence of a different learned use of the cue. Many elements of the agent changed at once. A difference between forecasts and actions can localize which consumer struggles.

## A source-level discrepancy before forecasting

The native observation and reward tapes check out against the raw recorded games. I also checked whether the game's reward exactly equals “the currently requested object was touched”. I found 26 exceptions in 3,312,000 non-final transitions. All 26 were at transition zero. Of these 23 were in training, two on the maze DEV score and one in the small-maze probes. There were **no** further mismatches. The goals changed when the recorded rewards said they did.

I recreated every exceptional scene, once through the collector, once through the installed official Memory Maze 1.0.3 environment, and once with just the initial activation cleared. In all 26, the requested target was already active on reset. Both normal paths paid 1 without a new contact. Clearing the flag changed all 26 to zero and left the camera pose identical. Two unaffected control scenes remained unpaid. This localizes the disagreement to the reset state.

For benchmark fidelity keep the official recorded episode, including its initial state. For causal reassignments either model the start state consistently or flag the affected episodes explicitly. This sparse exception cannot explain the general motor result. [Count](first_contact.json) · [Simulator controls](initial_activation.json) · [Script](initial_act.py)

The active flag also matters for counterfactual assignment. I recreated all 48 large motor probes and all 96 DEV maze resets. There were **no** active goals in the 48 probe initial states. Three DEV worlds had at least one active target. One would invalidate only the original request, one would invalidate only a redrawn request, and one affects both. For the matched comparison I exclude the union (three worlds). The file also reports the original 94-world selection before this further check. [Exact masks](reset_eligibility.json)

## Result

The ordinary agent and new agent were replayed under the recorded assignment and the two counterfactual assignments. In the 93 reset-clean worlds, the first contact on which the two counterfactual histories disagree gives 93 comparisons with identical earlier physical trajectories and rewards. The histories carry different instructions, and the agents use their own resulting beliefs.

| Same contact under alternate assignments | Earlier maze world | Pilot |
|---|---:|---:|
| Higher +1 versus 0 odds when appropriate, 93 comparisons | 88 | 89 |
| Both binary decisions correct, 93 comparisons | 75 | 74 |
| Increase in predicted payout probability on the appropriate instruction | 74.8 points | 73.1 points |
| Both correct, large-maze subset, out of 47 | 32 | 34 |
| Both correct on all 385 divergent contacts, some with different earlier rewards | 334 | 325 |

The difference on getting both right in the 93 clean comparisons is −1.1 [−9.7, +7.5] points. This strongly supports access to the instruction at contact. It leaves the comparison of the agents unresolved. A contact is usually apparent in the current view. Neither a correct decision here nor a forecast response isolates a need for long memory.

### Why looking only at overall reward error misses a change

| Reward loss, nats per transition, 93 clean worlds | Earlier | Pilot | Increase, pilot minus earlier |
|---|---:|---:|---:|
| Original instruction, all 93,000 | 0.00409 | 0.00453 | +0.00044 [−0.00014, +0.00112] |
| Original, 822 rewards | 0.13690 | 0.27546 | +0.13856 [+0.11193, +0.16555] |
| Redrawn, all 186,000 | 0.00324 | 0.00289 | −0.00035 [−0.00091, +0.00029] |
| Redrawn, 789 rewards | 0.14531 | 0.27403 | +0.12872 [+0.08347, +0.17298] |
| Redrawn, 15,881 unrewarded touches | 0.01671 | 0.00882 | −0.00789 [−0.01128, −0.00472] |

The pilot is better at rejecting incorrect touches and worse at scoring real payouts. This tradeoff is compatible with seeing many fewer rewarded contacts in training. It is not proof of a causal role for their frequency or for retrieval, since training changed both. [Exposure](EXPOSURE.md)

The CPU forecast scores on the original 96 native tapes have correlations 0.99985 with the pilot and 0.99985 with the earlier agent, with mean signed errors −0.000004 and +0.000014 nats, respectively. The older replay resumed at the next missing world after a stopped CPU worker. The three histories were scored before any threshold was examined. The two-bin test compares +1 and 0, the game's possible immediate rewards. The proper log loss is over the full categorical outputs.

[Replays](reward_counter.py) · [Scoring](counter_scores.py) · [Results](goal_rewards.json) · [Original GPU readings](maze_reward_2.json)
