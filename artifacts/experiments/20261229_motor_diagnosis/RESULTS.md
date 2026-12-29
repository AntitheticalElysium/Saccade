# What is wrong with the maze motor: it forgets the walls, not its intentions

**For:** the user and Codex. 29 December 2026. December's motor (one training), played and read again; [plan and marks](PLAN.md), all written before the results they judge. What the literature measured about corrected games is on [its own page](LITERATURE.md).

## Short answer

- **It isn't a problem of intention.** The motor does hesitate, turning left and right on the spot in 27% of its steps. But when it is made to keep to its own choice, it no longer hesitates and scores no more.
- **It knows where the thing is, and not how to get there.** It remembers things for as long as you like, but a wall for about four frames, the span of its direct view of the past. Older walls are in its memory, and it doesn't look them up.
- **So it heads for the thing, and gets stuck behind walls,** like a fly at a window.
- **Corrected games were not the cure:** a third of its lessons came from them. A motor that never had one has the same weakness, to the same degree.

## 1. Hesitating is a symptom

48 official small mazes. The motor sees, remembers and thinks as it did; only the command that is given changes.

| What is given | Score | Gain | Commands changed |
|---|---:|---:|---:|
| Its own command | 16.3 | | |
| **It must keep to the side it has chosen,** until it has gone half a metre | 15.6 | **−0.7** [−2.8, +1.2] | 16% |
| ... until it has gone a whole square, 2 m | 12.9 | **−3.4** [−5.9, −0.9] | 25% |
| The teacher's command, where the thing is known and out of view | 23.6 | +7.3 [4.8, 9.9] | 12% |
| **... only at detours** (the way starts 60° or more from the thing's direction) | 21.5 | **+5.2** [3.0, 7.6] | **5%** |
| ... only elsewhere | 19.1 | +2.9 [0.8, 5.1] | 7% |
| The teacher's command while it explores | 16.5 | +0.2 [−2.1, +2.5] | 4% |
| *The teacher alone* | *27.4* | | |

- **Kept to its choice, it paces** up and down the corridor beside the thing instead of turning on the spot. In one lost game it walks to and fro under one wall for 860 steps; both ends are open. The longer it must keep to a choice, the worse it plays: its choices are wrong too often to be worth keeping.
- **Detours carry the loss:** 71% of what help brings in all the moments it must remember, for 5% of its commands. Against *elsewhere*: +2.3 [0.4, 4.3].
- **Exploring isn't where it loses,** in small mazes.

## 2. It remembers things for as long as you like, and a wall for about four frames

On 48 recorded walks of each size that no motor learned from. How often the motor turns to the right side:

| Last seen | **Where the thing is** (the way is open) | | **The wall that decides** between left and right | | |
|---|---:|---:|---:|---:|---:|
| | small mazes | large | small mazes | large | *large, a motor that only watched* |
| in the last 4 frames | 98% | 94% | **85%** | **82%** | *76%* |
| 5 to 16 frames ago | 91% | 86% | 58% | 63% | *64%* |
| 17 to 64 frames ago | 91% | 84% | 43% | 45% | *56%* |
| longer ago | **97%** | **89%** | **34%** | **44%** | *45%* |

- **A coin gives 50%.** Under it, the motor goes toward the thing, which is then the wrong side.
- **It does know the recent walls,** and isn't just going on turning: 80% even when its body was turning the other way.
- **The old walls are in its memory.** A planner given nothing but the points that Saccade has stored (81 a frame) finds the teacher's command in **100%** of the moments in small mazes and **97%** in large ones. The motor finds 78% and 67%; a planner that sees only the present frame, 70% and 63%.
- **The last column** is the motor of 26 December: 5 million lessons, never a game of its own, never a correction, and the way of asking that AW1.6 has.

## 3. A teacher with that one defect plays like it

The scripted teacher never hesitates. It keeps no intention either: it decides afresh at every step. Made to forget walls on its way to a thing it knows:

| It remembers walls for | Small mazes | Large mazes |
|---|---:|---:|
| those in view only | 10.1, hesitating in 63% of its steps | |
| **4 steps** | **13.5** | **7.3** |
| 16 steps | 26.5 | **54.0** |
| 64 steps | 27.2 | 52.4 (December) |
| always | 27.4 | 73.4 |
| *The motor* | *16.3* | *15.5* |

- **In large mazes, what separates 7 points from 54 is remembering a wall for 16 steps instead of 4.** The best published agent scores 54.1 there.
- **Three of my predictions missed.** The motor doesn't lose the same mazes as the teacher that forgets, any more than it follows the teacher itself (0.61 and 0.63 over 48 mazes). In large mazes the 4-step teacher falls just under the motor's interval (7.3; 8.1 to 24.2): the motor knows a little more than four frames. And I expected its
  swings to last about as long as its view, 4 steps: it turns back after 1 or 2, like the teacher that forgets at once. Where it gets stuck, it does worse than its short memory allows. The table by age is the evidence, not these.

## 4. What it isn't

- **Not its memory:** the walls are stored (above).
- **Not the lessons' draw:** a lesson shows 5,120 memories drawn at random. The same planner answers 98 to 100% of them from that draw.
- **Not only its own unfamiliar games.** The weakness shows on recorded walks, where nothing it does matters. There is a part of it all the same: the first time it stands in a square, it takes the right side in 60% of its own games' moments against 69% on recorded walks with the same angles, 8 points less [2, 14] (`in_memory.py first`).

## 5. Does it need its own games, corrected?

*The control is training (started 13:33, about 85 minutes): December's motor again with everything the same, but its own corrected games never join its lessons. Its first 50 updates repeat December's to the fifth digit. [Marks](PLAN.md#the-second-question-does-it-need-its-own-games-corrected) are set.*

## What this can't tell

- **One motor, one training.** The intervals are over mazes.
- **Why it never learned to look walls up.** The information is there and so is the need: old walls change the next command in 19% of the lessons in small mazes and 25% in large ones.
- **A flawed instrument of mine** (*told*: only the side was corrected) made loops of its own and was stopped after 12 mazes. The plan also had the large mazes played under each change; the recorded walks and the scripted teacher took their place.

**A fact for the design.** With the teacher's next *eight* commands as the lesson (Dreamer 4, SIMA), old walls would matter in 44% and 54% of the lessons, over twice as many.

## Programs

`steer.py` plays (`run.sh`), `read.py` reads the scores, `stuck.py` where it gets stuck, `in_memory.py` what is stored and how old, `forgets.py` the teacher with one defect, `recorded.py` a motor's answers on recorded walks, `watch_only.py` the control (`watch.sh`). Games and logs: `~/.cache/saccade_runs/20261229_motor_diagnosis`.
