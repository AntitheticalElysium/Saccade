# AP1.6: results

**For:** the user and Codex. 29 December 2026. The maze agent on the shared memory, with three rounds for Mamba ([the plan and its marks](PLAN.md), written before any result). Trained on 28 December from 12:15 to 23:47: 25.6 million frames in 11 h 32, one seed, exact position and distances, no motor. Read on the 96 held-out mazes, which nobody learned from.

## The marks: all three pass

| | Mark | AP1.6 | |
|---|---|---|---|
| **Places out of view for 65 steps or more,** redrawn: error in colours, over that of December's finished agent | the whole 95% interval under 1.05 | **0.970** [0.941, 0.998] | passes |
| **Places in view,** the same | under 1.05 | **0.957** [0.952, 0.963] | passes |
| **The reward foreseen at the first touch** of the thing asked for (841) | at least 0.90 | **0.966** [0.953, 0.977] | passes |
| ... of another thing (377) | at most 0.05 | **0.001** [0.000, 0.004] | passes |

So what comes next can be built on it, as the plan says. (The first line covers all 11,349 hidden cells: 0.966 [0.937, 0.997] where the place was once seen from a similar direction, 0.979 [0.920, 1.035] where only from others. My first version gave the former alone; Codex corrected it.)

**The training's own monitor,** against December's at each checkpoint: 1.05, 0.95, 1.02, 0.97, 0.98, 1.06, 0.95, 0.98, 1.00, 1.01.

## The rest, against December's agent

| | AP1.6 | December's |
|---|---:|---:|
| **Memory:** how much larger the error of hidden places is without it | 3.9 times [3.5, 4.2] | 3.7 [3.4, 4.0] |
| ... of those only ever seen from other directions | 2.8 [2.4, 3.2] | 2.7 [2.4, 3.1] |
| ... after turning right round (the frozen judge: error saved) | 349% [312, 391] | 329% [293, 368] |
| **Walls:** how much of the motion it holds back at one (truly 64%; without seeing 10%) | 70% [66, 74] | 70% [67, 74] |
| **Commands:** its motion is nearest to its own command's | 99.1% | 99.1% |
| ... its picture is (chance: 17%) | 90.7% | 90.1% |
| **Instruction:** right under both, on the same walk ([Codex's test](paired.py), 1,019 pairs) | 97.2% [96.0, 98.2] | 97.3% [96.1, 98.3] |
| **Distance** read from a view drawn from pure noise: the middle error | 1.9% | 2.2% |
| **All rewards,** thousandths of a nat per step | 1.36 [0.92, 1.86] | 1.54 [1.04, 2.11] |

- **It is December's agent or slightly better, everywhere.** The gains in pictures are small and certain (3 to 4%). The rest is level.
- **It is misled less by wrong contents.** With another maze's contents in the place of its own, hidden places get 6 times worse instead of 7.7. I don't know why.
- **For the next reward, Mamba's memory is worth nothing measurable** (0.0 to 0.1 thousandths), as in December and as foreseen in the plan.

## The three rounds

**Silencing any of them, or all, costs nothing measurable,** in 96 mazes lived again with only that changed:

| What Mamba's rounds may find | The next reward costs (thousandths of a nat; its whole loss is 1.36) | The next picture's error |
|---|---:|---:|
| nothing in round 1; 2; 3 | -0.03 [-0.09, 0.01]; -0.01 [-0.02, 0.00]; 0.00 [-0.01, 0.00] | 1.000 times |
| each round *deaf*: it asks what it would have asked had it heard nothing | 0.00 [0.00, 0.00] | 1.000 |
| a memory *without echoes*: as if Mamba had recalled nothing while living it | 0.00 [0.00, 0.01] | 1.000 |
| another maze's memory | 0.05 [-0.01, 0.13] | 1.000 |
| nothing at all | -0.04 [-0.10, 0.01] | 1.000 |

- **As the plan foresaw.** One step ahead, with its exact place given, a maze asks nothing of Mamba's memory that its own state doesn't already hold. So this says nothing for or against following up on an answer; and echoes do no harm, since nothing hangs on what is recalled.
- **They do ask, each in its own way.** The first blends about 45 moments, mostly those with the same instruction (38% of its question). The third picks out a few (7; the best one weighs 47%), mostly by belief (27%). Hearing the earlier answers turns a later question by 7 to 9%.
- **By the plan, their first real job is the sense of place.** If they stay idle there too, they go.

## The eye

It passed its test at 90% and at 100% of the training, and is in use since. Before that, looks were random. **It never was worse in any way that matters:** from 30% on, its looks and random ones gave the same pictures within 0.0002 nats, so passing hangs on luck. December's eye passed at 30%, then missed five of its seven later tests, but an eye that has passed stays until it is clearly worse. One step ahead, a maze gives a look almost nothing to earn (24 December).

## What it can't say

- **One run, many differences.** AP1.6 differs from December's agent by the shared memory, the three rounds, the outcome filed with its command, and random looks for most of its life. None of them can be credited alone.
- **One step ahead, with exact places.** Dreams are read [apart](../20261228_maze_dreams/PLAN.md). Doubt about its own place comes with the fine-tunes ([PLACE.md](../../../saccade/design/PLACE.md)).

## How it was read, and two corrections to the programs

- `read.py pictures`, `rewards` and `contacts`; `frozen_judge.py`; `paired.py`; `read.py rounds`. December's last checkpoint had never been read by the pictures' judge, so it was read tonight on the same cells.
- **The kernels weren't pinned in my reading programs:** Mamba's kernel chose its settings anew at each start, so two readings of one agent differed by rounding (their averages agree to three digits). They are pinned now, and two readings agree to the last bit.
- **The frozen judge was slow** (50 minutes). It now draws many situations at once: 32 minutes, same answers. `count` and `parts` are left out: the first asks a faulty question ([24 December](../20261222_maze_3d/RESULTS.md)), the second is about December's memory.
