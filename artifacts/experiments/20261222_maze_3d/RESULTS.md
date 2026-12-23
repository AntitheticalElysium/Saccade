# The maze pilot at its first checkpoint: a gain

**For:** the user and Codex. 23 December, 22:45. AP1 on Memory Maze, 2.56 M frames (a tenth of a full run), one seed, judged on 96 held-out mazes by the [frozen judge](../20261223_maze_judge/RESULTS.md). It has stopped, as agreed. Everything it printed: `pilot_01.txt`.

**Verdict by the agreed rule: gain, so the recommendation is to continue.** The full run needs the user's word.

| Question | Reading | Answer |
|---|---|---|
| **Does it remember places unseen for 65 steps or more?** | Without its memory the error is 74% larger [69, 79]; with another maze's, 158% larger | **Yes** |
| **Even from directions it never saw them from?** | 52% larger without [45, 59] | **Yes** |
| After turning right round? | 91% larger without [84, 100] | **Yes** |
| Does it know walls? | It holds back 68% of the motion at a wall; the truth is 64%, and a model that can't see manages 10% | **Yes** |
| Do its commands count? | The predicted motion is nearest to its own command's 96% of the time, the predicted picture 78% (chance 17%) | **Yes** |
| Can a hidden object be found in what it stored? | 91% from each stored value, 94% from all four; 78 to 81% and 86% from an untrained network | **Yes, and learning helped** |
| Does it know how far things are? | Distance within 15% in 77% of cells (untrained 21%) | **Yes** |
| **Does it follow the instruction?** | On touching the object asked for, it gives the reward 16%; for another object, 3% | **Not yet:** right order, far too timid. Rewards are rare: about nine a maze |
| Is there something for the eye to learn? | Two noisy scorings of the looks agree at 0.89 (AP1.5 at the same point 0.85, untrained 0.14) | **Yes** |
| Is the learned eye served? | It predicts pictures better than random looks, but rewards worse (−0.022 [−0.032, −0.015]), so the release test refused it | **Not yet,** and the guard did its job |

## Which new parts earn their place

| Part | Without it, on places long unseen | |
|---|---|---|
| Turning what is recalled towards the present view | 10.4% worse [9.2, 11.5] | Clearly worth it. In the facts test it had seemed small (+1.0) |
| The direction in the choice of sightings | 1.2% worse [0.8, 1.5]; no effect from new directions | Little so far, where the facts test had promised most (+9.8 points). It may come later, or turning may already do its work |
| The sensory record | 10.0% worse [7.1, 14.2] | Worth it |
| Recalling while writing | no effect | Not needed so far; it costs little |
| The last sensed motion, for the movement head | 28 times worse | Essential |
| Its own motion, told to Mamba | no gain; rewards 6.6% ± 3.2 better without it | To watch |

## Limits

One seed, one checkpoint. Exact position is given: a rover will have to estimate it. Mamba's own memory can't be judged here (no hidden rules). The object test's colours are easy: an untrained network already scores 80%.
