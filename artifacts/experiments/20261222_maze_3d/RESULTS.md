# AP1 on Memory Maze: the finished run, then the pilot

## The finished run (24 December, 18:18)

25.6 M frames, one seed, the tenth and last checkpoint. The same readings as the pilot's, on the same 96 held-out mazes, plus 48 where the player turns right round. Everything printed: `end_10.txt`.

| Question | Pilot (2.56 M frames) | End (25.6 M) |
|---|---|---|
| **Places unseen for 65 steps or more:** error without its memory | 74% larger [69, 79] | **249% larger** [233, 265] |
| from directions it never saw them from | 52% [45, 59] | **163%** [144, 184] |
| after turning right round | 91% [84, 100] | **329%** [293, 368] |
| the error itself, with its memory | 0.0360 | **0.0133** |
| Motion held back at a wall (truth 64%, blind 10%) | 68% | 70% |
| Own command's motion the nearest of six; own picture (chance 17%) | 96%; 78% | **99%; 90%** |
| **Reward for touching the object asked for; another** (fresh contacts, see below) | 90%; 14% | **96%; 0.03%** |
| Hidden objects found in what it stored (untrained 82%) | 91.5% | 92.2% |
| the same, objects never asked for before (untrained 48%) | 73% | 76% |
| the same, objects only ever seen small (untrained 0%; 285 questions) | 9% | 11% [0, 28] |
| "Never seen", said rightly (untrained 90%) | 92% | 98% |
| Distance within 15% | 77% of cells | 96% |
| **What the best look adds to the next picture,** scored again | 0.027 [0.025, 0.030] | **0.004** [0.003, 0.005] |
| the same, when the look can't know which part will be asked about | 0.011 [0.009, 0.013] | 0.001 [0.0003, 0.002] |

**The judge's verdicts:** memory gain, gain from other directions, gain after a whole turn, walls known, commands followed, instruction "not followed". The last one is the question's fault, not the model's.

### The instruction is followed, and already was at the pilot

The judge asks "had this object been asked for, would touching it pay?" at every touch. In 16,412 of its 19,087 touches the body was already against the object the step before. **The game never gets there:** the first contact pays and changes the instruction, and the new one skips whatever is being touched (`memory_maze/maze.py`). In none of the 16,412 was that object really the one asked for. The model answers "no reward", and the judge marks it wrong.

On the 2,675 fresh contacts (`instruction.py`, from the saved answers; `instruction.txt`):

| The reward it expects | Pilot | End |
|---|---|---|
| Touching the object asked for | 0.90 [0.89, 0.91] | **0.96** [0.95, 0.97] |
| the same, when another one was really asked for (811) | 0.86 | 0.95 [0.92, 0.97] |
| Touching another object | 0.14 | 0.0003 |
| Near an object, touching nothing | 0.007 | 0.0006 |

So the instruction decides, not the history: over the same steps, changing only the instruction moves the reward from one object to the other. The trainer's own loss agrees: another object asked for multiplies its reward error by 148. **I was wrong to call the pilot "far too timid":** it already gave the right object 0.90; its real fault was paying for the wrong one 14% of the time, now gone. This split was made after seeing the readings. It rests on the game's rule, not on the model's answers. The frozen judge is unchanged; its reward question should be asked only of fresh contacts from now on.

### The eye has almost nothing left to earn here

The eye has been in use since the third checkpoint. Against random looks, its gain on pictures went 0.030, 0.016, then about 0 from the third checkpoint to the last (0.0002 [0.0000, 0.0004] for the one in use at the end); on rewards, never clearly above 0. **The pay ran out, rather than the eye failing to collect it:** the eye test involves no learned eye, and what the best of the 49 looks adds fell sevenfold. Before a reward the best look adds 0.031, which is what chance gives an untrained network.

A likely reason, not tested: the mazes stand still, the coarse picture shows most of what comes next, and the memory supplies the rest. One thing a glimpse could still bring is the objects only ever seen small, where every source stays near 10%. One-step prediction doesn't pay for that.

### Which new parts earn their place, at the end

How much worse the finished model gets when a part is taken away. A model trained without the part could make up for some of it, so these are not what the part is worth.

| Part removed | Places long unseen | From new directions only |
|---|---|---|
| **Turning what is recalled towards the present view** | 122% worse [113, 131] (pilot 10%) | 91% [78, 104] |
| The sensory record | 22% [14, 37] | 35% [16, 64] |
| The direction in the choice of sightings | 2.1% [1.3, 2.8] | 0.3% [−0.8, 1.4] |
| Recalling while writing | 1.2% [0.9, 1.4] | 0.3% [0.1, 0.5] |

Its own motion, told to Mamba, still changes neither pictures nor movement; on rewards it can't be told (51% ± 62). The movement head needs the last sensed motion (154 times worse without).

### Limits of the finished run

One seed. One step ahead only: nothing here is a dream. The judge's looks are random, not the eye's. Exact position is given, which a rover won't have. Mamba's own memory can't be judged in mazes without hidden rules. The objects' colours are easy. The 96 final mazes haven't been touched.

The error on held-out mazes was flat at the end (0.00181, then 0.00179) with the learning rate at its floor. More of the same training would add little.

## The pilot at its first checkpoint: a gain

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
| **Does it follow the instruction?** | On touching the object asked for, it gives the reward 90%; for another object, 14% (fresh contacts; corrected on the 24th, see above) | **Mostly:** it still pays too often for the wrong one |
| Is there something for the eye to learn? | Two noisy scorings of the looks agree at 0.89 (AP1.5 at the same point 0.85, untrained 0.14) | **Yes** |
| Is the learned eye served? | It predicts pictures better than random looks, but rewards worse (−0.022 [−0.032, −0.015]), so the release test refused it | **Not yet,** and the guard did its job |

### Which new parts earned their place at the pilot

| Part | Without it, on places long unseen | |
|---|---|---|
| Turning what is recalled towards the present view | 10.4% worse [9.2, 11.5] | Clearly worth it. In the facts test it had seemed small (+1.0) |
| The direction in the choice of sightings | 1.2% worse [0.8, 1.5]; no effect from new directions | Little so far, where the facts test had promised most (+9.8 points). It may come later, or turning may already do its work |
| The sensory record | 10.0% worse [7.1, 14.2] | Worth it |
| Recalling while writing | no effect | Not needed so far; it costs little |
| The last sensed motion, for the movement head | 28 times worse | Essential |
| Its own motion, told to Mamba | no gain; rewards 6.6% ± 3.2 better without it | To watch |

### Limits of the pilot

One seed, one checkpoint. Exact position is given: a rover will have to estimate it. Mamba's own memory can't be judged here (no hidden rules). The object test's colours are easy: an untrained network already scores 80%.

## The run to the end: two stops, and a leak at checkpoints

The run went on from the first checkpoint on 23 December at 23:45 and stopped on the 24th at 05:04 and 12:18, just after the fourth and eighth checkpoints, out of graphics memory. It restarted by itself from those checkpoints and lost a minute or two of training each time.

**Cause.** Each checkpoint leaves about 0.22 GiB behind (peak 4.07, 4.28, 4.54, then none left). The diagnostic of the encoder's gradients keeps its computation graph and never frees it, and since the memory was added that graph can't be collected: the memory's run holds its reads, the reads their graph, and the graph, through the layers' replay functions, the run. `leak.py` shows it on the CPU: an ordinary update leaves 0, the diagnostic the same amount at every call, and the diagnostic followed by one pass that frees the graph 0. AP1.5 grew by the same 0.22 GiB a checkpoint; the first AP1, without the memory, didn't.

**Effect.** Memory only: the diagnostic changes no gradient and no random draw. The third start reached the end.

**Fix,** not applied yet: one line at the end of `encoder_grad_norms`, here and in `saccade/train.py`, which has the same code. Codex's GPU check of the memory is running and pins that file, so it waits for its end.
