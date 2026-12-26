# Why did the maze swap hurt more on a previously rewarded target?

After observing the 5,000-update teacher results, I noticed that the same-world advantage on goals with no pixels for 65+ steps differed between goals rewarded on an earlier visit and others. The 1,504 paid decisions come from just 10 mazes. This is exploratory and is not an additional gate. A paid target has other distinguishing properties. These games may have more exploration or fewer unknowns, earlier movement may itself be informative, and conditions may change what its direct question is capable of finding.

First reuse the native choices on all windows and both checkpoints. Report the numbers of mazes, concentration, leave-one-donor-pair range, equal-maze-weighted estimate, never paid in a game with another payoff, and the subset where both situations co-occur. Check whether the difference is visible already before the outcome fields join. No matched causal claim on this basis.

Then, for a new CPU test on the 5,000-update agent, choose one window per eligible maze, the one with the largest number of steps satisfying these rules. It must be a valid, known target absent for 65 steps, with an earlier success on the same target. To test enough neighboring moments the last such event must be at least 25 steps before the window and at least 25 after reset. Hold all sensor records, the sampled evidence, the instruction and the real world calculation fixed. At every tested decision and preceding motor steps in that window, suppress only the motor's direct access to the pair of frames straddling the earlier success (the row whose outcome is the payoff and the row receiving it). Compare nearby equal-sized sets before and after. Repeat with nine consecutive rows centered on the payoff versus equal spans 20 steps before and after. Also withhold only the two explicit consequence fields on that event, retaining its other contents, its location, and the memory of having been there. All conditions use the same samples, with candidate counts and actual attention recorded for interpreting nulls. Give the last-64, intact, and empty controls. 

Prioritize the teacher action's log probability and report accuracy, change of choice, coverage and support as well. Check the identity of the windows and agreement with the native predictions. Withholding a row from this reader preserves later Mamba states and indirect evidence via the world. A result can identify dependence on specific evidence within this pathway. It cannot identify the effect of having earned a reward in life or prove that the policy would navigate successfully.

### One further pathway check

In the separate [12-maze instantaneous test](CUE_TEST.md) both halves independently chose the same query in the 5,000-update motor, the last head of the first token after the look at round 1. At 2,500 updates the halves disagreed. The 10 mazes with enough earlier paid requests share one maze with that 12-maze study. Before the paid-target replay, add an exploratory denial of the selected answer and, separately, each of its three peer answers in the same token on these windows. Measure what that specific query weights at the earlier paid moment. Also report the result on the nine nonoverlapping mazes. Strong address selectivity need not imply a causal route to the command. Withholding a whole head affects all the evidence it conveys.

## How much did the model depend on being in the right maze?

Here the requested object was previously noticed, its actual pixels were absent for at least 65 decisions and the teacher had an action. That gives 10,980 decisions. The corrected and previous teachers give *exactly the same action* on these rows. The intervention keeps the external instruction, world and Mamba intact and changes only which store the motor can reach directly. The measure is accuracy with its own store minus accuracy with the other maze’s.

| Earlier success in this replay | Decisions | Mazes | Penalty at 2,500 | Penalty at 5,000 |
|---|---:|---:|---:|---:|
| Same target | 1,504 | 10 | +1.66 [−2.92, 4.19] | **+12.90 [7.40, 19.44]** |
| No earlier success for this target | 9,476 | 42 | +1.88 [0.73, 3.03] | +0.81 [−0.67, 2.36] |

These are percentage points. The first group has 11 distinct map-and-target pairs, clustered in nine donor pairs. The second has 68. At 5,000 the first group's same-maze benefit is +14.51 points with equal weight per maze, and ranges from +10.95 to +15.91 when dropping each donor pair in turn. Among requests to an unpaid target on a walk where something else had paid, it is only +0.34 [−1.76, 2.42]. The split is about the **requested** object.

The growth in the first group's advantage is +11.24 [6.66, 16.67] points, and its advantage grew +12.30 [7.53, 17.94] points more than in the other group. Restricting to the seven mazes containing both kinds of requests gives +15.20 [8.97, 21.01] points for the difference of changes. This is an encouraging learned specialization. The two groups still have different histories. The two ages differ in amount of experience, supervision and field availability. It would be a mistake to credit one field based on this trend.

[All subgroup estimates](grounded_goal.json) · [Changes on matched rows](prior_pay_progress.json) · [Code](paid_progress.py)

## Why Claude's figure is 14.1 and mine is 12.9

[Claude’s table](../20261225_grown_together/readings-maze.md) uses the teacher's notice threshold. A currently smaller object can still be present. I separately evaluated the exact rule from his code. With fewer than 25 pixels for the last 65 steps, there are 1,597 previously rewarded decisions and 10,088 others. The penalties reproduce at 14.09 and 0.71 points, respectively. With zero actual pixels for those steps there are 1,504 and 9,476, and the costs are 12.90 and 0.81 points. All ten rewarded mazes show some cost at 5,000 under both rules. Omitting the belief term from matching costs 6.70 points under Claude's definition and 5.85 under mine. That tells us which field helps matching. It cannot identify the event or the returned contents on its own. [Full check](thresholds.json)

## What uses a particular earlier success?

There are 521 decisions after the tighter context requirements and window selection. The median preceding successful touch was 301 steps earlier. The CPU replay's factual command agreed with the logged GPU choice on 92.5% of these decisions. The CPU uses different random draws of offered patches. Within all CPU conditions the draws were held fixed. All ten earlier encounters were available on every scored decision.

| What is withheld from the motor | Accuracy cost in points | Increase in teacher log loss, nats |
|---|---:|---:|
| Direct access to everything earlier than 64 | 17.08 [5.52, 27.98] | 0.281 [0.102, 0.463] |
| All direct memory | 19.00 [8.04, 29.90] | 0.300 [0.142, 0.500] |
| Pair straddling payoff | 0.38 [−0.55, 1.71] | −0.003 [−0.009, 0.004] |
| Nine frames around payoff | 6.91 [0.00, 15.24] | 0.090 [−0.005, 0.209] |
| Nine frames, relative to deleting nine nearby frames | 6.24 [−0.83, 14.88] | 0.088 [−0.007, 0.207] |
| Only payoff and surprise, in the original payoff row | 1.54 [0.36, 3.10] | 0.005 [0.002, 0.011] |

The nine-frame edit changes 13.4% of commands. Its *incremental* command-change rate over the neighboring controls is 12.2 [4.2, 21.6] points. The direction of those changes matters. On this panel the effect on getting the teacher's command right is suggestive, with considerable variation between mazes.

Removing the two explicit fields but keeping the original row shifts the score in favor of withholding them in only one of the ten mazes. The teacher log score gets worse on nine. On the nine mazes outside the original cue study, the increase in log loss is 0.0026 [0.0013, 0.0040] nats. This small result qualifies the claim that the motor ignores consequences altogether. The earlier exam disabled only one field's role in the score at a time. Here both fields were disabled in both the score and the delivered contents, precisely on the relevant row. Removing the entire row allows other entries to replace it. These comparisons should not be added together.

**What the questions find.** A follow-up picked the question with the highest *excess* attention to this pair of frames over its neighbors using every maze except the one being graded. That question assigned **33.2% [19.2, 48.5]** to the earlier success on the held-out maze, while those two frames provided 0.38% of offered patches. Selection alternated between two post-look queries. This is evidence of finding a past encounter, independent of which command the teacher wanted. The small number of mazes matters, and this diagnostic does not select the query most effective for controlling behavior.

The single question identified in the separate goal-switch test assigned 13.4% to the event and 30.6% to the nine-frame region. Withholding its answer changed 6.3% of commands but **improved** the teacher's log score by 0.0318 [0.0046, 0.0645] nats on this subset. Even outside the overlapping maze, improvement was 0.0327 [0.0008, 0.0683]. It supplies other information too. An observed selective head is not necessarily the most useful route for action. This was an extra analysis after identifying that head, with multiple alternatives examined. I would leave it intact.

[Intervention results](paid_goal_edit.json) · [Held-out query selection](specialists.json) · [CPU intervention](goal_episode.py)
