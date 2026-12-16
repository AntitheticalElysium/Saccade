# A distant action–outcome association in AP1

![Matched removal of reward or command and failed-placement control](memory.png)

The largest discovery came from challenging the **start state** used for the value study. No agent weights changed. All target commands came after real observations. I held past and present gaze fixed throughout the interventions. In particular the look decision is not allowed to alter the observation sequence in response to edited feedback.

## From a return discrepancy to a memory test

On the 192 roots, I evaluated the model's own forecast just before each of the next 15 real frames. The commands, all later observations and all later outcomes were identical. Only the evidence at the start of the 96-view prefix differed. The sums are discounted by .997. The actual recorded payoff was .2702.

| State before the 96-view prefix | Sum of forecasts | Absolute error | Expected number of rewards ≥ .5 |
|---|---:|---:|---:|
| Reset everything | .3863 | .2776 | .4419 |
| Carry only earlier S4D | .3959 | .2827 | .4511 |
| Carry only earlier Mamba | .2575 | .1591 | .3125 |
| Both from episode start | .2597 | .1600 | .3140 |

The full history reduced absolute error by .1175 [.0657, .1804], or 42%. For the 46 episodes with over 96 additional observations before the prefix, the forecast sum fell from .354 to .052. The largest change in a single game contributed at most .0229 to the overall signed difference. These forecasts consume Mamba's state. The world-relative stores cannot directly enter them. The matched short control agreed with the other CPU calculation to mean absolute deviation 0.0000016 over 2,880 values.

This is a teacher-forced sum of next-step predictions. It is not a 15-step prediction made in advance. The comparison identifies information present in the recurrent state after a long delay. The same treatment was separately tested on autonomous rollouts.

### Which information was missing?

In the original panel, 199 commands in 73 games attempted a crafting or placement action for which the same command had received an achievement before the cut and none within the replayed context. No second achievement was delivered. The short context assigned a 5.095% mean chance to another large reward, compared to .00231% with full history. Treat a large reward (≥ .5) as a proxy only. I reconstructed every observed reward as achievement change plus 0.1 times health change. Of 63 real achievement gains, one incurred enough damage to give a net .3.

I removed the earlier +1 component while preserving the health contribution and all later perceptions. On 189 trials with a different old award available, this raised the mean probability of a large reward to 2.79%. Removing the nearest different award instead gave .00235%. Only six games had changes over 10 percentage points, concentrated in stone and furnace placement. Many of those 189 attempts could not actually place anything. This discovery panel motivated an independent test.

[Initial controls](lifetime.json) · [Prior payments](repeated.json) · [Distant reward intervention](distant.json)

## Independent crossed test

I excluded all 192 discovery games. Before any new predictions, I required both stone and furnace placement to have earned an achievement earlier in the episode. At least 96 intervening steps later, each action had to create its corresponding new adjacent tile again, with no new achievement. This selected 172 other games. I took the first eligible successful repeat for each action. There were 344 forecasts. The lag from reward input to query ranged from 96 to 531 steps, median 168.5. Success is used for retrospective cohort selection. Neither the model nor the reader gets that outcome before forecasting.

I computed all five variations in parallel with identical sensory embeddings. The edited quantity is the old reward input or the old motor token sent to Mamba, once. All other inputs are unchanged, including real imagery, gaze, commands at test time and the record throughout. Erasing a command means substituting the ordinary no-op token. Removing an award means subtracting exactly 1 from the corresponding feedback. The environment is never re-simulated under the edited event. This is an intentionally inconsistent past used to test dependence on a particular signal.

| Probability of large reward at successful repeat | Intact | Remove stone +1 | Remove furnace +1 | Replace old stone command | Replace old furnace command |
|---|---:|---:|---:|---:|---:|
| Repeat stone placement | .006% | 55.0% | .004% | 84.6% | .006% |
| Repeat furnace placement | .004% | .004% | 63.6% | .005% | 81.3% |

Removing the matching reward versus the other reward changed the forecast by **59.29 percentage points [54.95, 63.59]**. Replacing the corresponding past command changed it by **82.97 points [79.57, 86.09]**. The within-game mean difference had the same sign in all 172 games. Effects for individual items exceeded 10 points on 80.2% and 94.8% respectively. For the 123 queries at least 200 steps after feedback, the reward contrast was 59.9 points [52.9, 66.6]. This is selective sensitivity under controlled histories. The model has never been taught these labels as gaze targets or inventory rules.

### A control against a simple action-triggered response

132 of the games also contained a failed repeat of both commands after the same minimum delay. Using the first such attempts with the same intervention, the effect of hiding the matching reward was 7.72 points instead of 57.76 points on successful repeats in these same games. The paired difference was 50.04 points [45.03, 54.98]. Removing the earlier command gave a 68.58-point difference between successful and unsuccessful attempts [63.50, 73.08]. The latter two conditions necessarily differ in the real state at the later trial. The earlier intervention within each condition remains controlled.

The evidence supports two separable contributions to the forecast. Experience of a previous action linked to a particular outcome suppresses forecasting that payoff again. The current opportunity for the action to work also matters. The nonzero effect on failed attempts shows imperfection. A dedicated latent flag learned per action could implement this behaviour. The experiment cannot demonstrate abstract rule induction, intentional reasoning or a general one-shot learning mechanism.

[Success test](crossover.json) · [Failure control](negative.json) · [Exact code](crossover.py)
