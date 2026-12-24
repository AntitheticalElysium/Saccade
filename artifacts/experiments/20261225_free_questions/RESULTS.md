# Questions nobody assigned found the thing asked for, and beat the two I had chosen

25 December 2026, in the night. [Plan and amendments](PLAN.md) · [side by side](compare.txt) · [where the questions look](questions.txt) · [play](play.txt). Small motors on the frozen eye of the finished maze world, 16,000 updates each on the teacher's next command, one training run each, judged on
120 large mazes they never saw. These are readings for the design discussion, not a choice of architecture.

| Same command as the teacher | Must remember the thing | Then asked for another thing: goes there | Must remember old walls | Explores | Error (nats) |
|---|---:|---:|---:|---:|---:|
| Present view only | 39% | 39% | 42% | 47% | 1.141 |
| Free questions, parts mixed before comparing | 49% | 43% | 51% | 62% | 0.955 |
| My two questions (pictured goal, view from above) | 68% | 68% | 47% | 63% | 0.745 |
| **Free questions, like compared with like** | **71%** | **74%** | 49% | 64% | **0.661** |
| The same for places and ages too | 71% | 73% | 50% | 65% | 0.660 |

*Intervals are about ±2 points (±4 for old walls). On the same moments, free minus my two questions: +3.8 [2.6, 4.9] on remembering the thing, +5.9 [4.3, 7.7] when asked for another.*

## What came out

1. **The goal question emerges, sharp.** With no label of what to recall, 24 of the 128 questions put 57 to 97% of their attention on the thing asked for (0.5% if they looked everywhere equally). Asked for another thing, they move to it: 0% on the first, 93% on the new one.
2. **It answers Codex's worry about blended answers.** The best question's blended answer points **0.52 m** from a thing 16 m away and unseen for 64 steps, within 1 m in 85% of the moments ([place.txt](place.txt)). An untrained blend was 11 m off.
3. **The others ask by place.** Half of the questions follow what things look like, half where they are ([parts.txt](parts.txt)). Giving place and age their own comparison added nothing, so it isn't needed.
4. **What had to be right is one thing: compare like with like.** When the parts of a memory were mixed before being compared, the goal's look was lost, and the question never started ([start.txt](start.txt)). It was a fault of my first wiring, and the one of December.
5. **Nobody learned to use old walls,** and my view from above didn't help: 47% with it, 49 to 51% without. Such lessons are rare (5%).

## What this doesn't show

- **None of those we let play can play** (0 to 0.8; the teacher 14.9; [play.txt](play.txt)). From the first second, before any thing has been seen, they turn left, left, right, right. They keep no intention from one step to the next, their body turns on for a step after a command, and no recorded player ever stood like that: they agree with the teacher
  in 30% of their own moments, against 71 to 80% on recorded ones. My two questions fail in the same way, so play couldn't compare them. The real motor reads Mamba and its own last frames, and must also learn from its own games.
- **There is one nudge.** The goal is written like a memory, and the questions start with various amounts of care for resemblance to it, from none to much. That is a start, not a role: some questions turned away from the goal.
- One training run each. Frozen world, exact position, no belief, no glimpse.

## The recorded games gave the answer away

Trained on the games' own goals, a motor with no memory matched the teacher in 55% of the lessons that need one, and the motor with free questions copied the player: asked for another thing it still went for the first (41% against 36%). The recorded players knew the maze. The teacher now labels every moment
for each thing, and the goal is drawn apart from the player. The collection of 25 December is in that form.
