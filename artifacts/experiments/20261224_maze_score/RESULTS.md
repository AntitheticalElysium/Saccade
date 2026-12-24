# Can Saccade get a Memory Maze score, and would it mean anything?

**For:** the user and Codex, to discuss. 24 December 2026. No model was run or trained.

**Short answer.** Yes, with AW1 and one missing piece, asking the memory "where is the thing I'm asked for?". AL1 isn't needed for a score. The large maze is a very good test of memory, the small one a weak one.

## How much of the score is memory?

One scripted driver plays the official game (same mazes, lengths, physics and rewards). Only its memory changes (`players.py`, `table.txt`):

| The player | Small, 9 × 9 (1,000 steps, 48 mazes) | Large, 15 × 15 (4,000 steps, 24 mazes) |
|---|---:|---:|
| Knows the whole maze | 28.0 [26, 30] | 75.3 [70, 81] |
| **Remembers all it has seen** | **26.0** [24, 28] | **67.4** [59, 76] |
| Remembers 256 steps | 25.9 | 49.8 [43, 57] |
| Remembers 64 steps | 20.4 [18, 23] | 16.2 [12, 21] |
| Sees only the present | 7.1 | 9.6 |
| *Published:* human | 26.4 | 67.7 |
| *Published:* Dreamer; with longer credit; IMPALA (100 M steps) | 28.2; 33.2; 23.4 | 4.1; 5.6; 17.7 |

- **Large maze: three quarters of the score is memory beyond 64 steps.** Remembering everything scores like a human; the published learners score like a player that remembers 64 steps or less.
- **Small maze: mostly driving.** 64 steps already give 78% of the score. Dreamer beats our scripted driver there by driving better.
- The driver isn't perfect: it gets 80 to 86% of the published maximum (34.8 and 87.7).

Published numbers: [Pasukonis et al. 2022](https://arxiv.org/abs/2210.13383), Table 3.

## What Saccade lacks

1. **Asking by thing.** Today the memory answers only for places in the present view. The information is there: a small reader finds 92% of hidden objects in the stored codes ([maze results](../20261222_maze_3d/RESULTS.md)). A motor needs it as a place to go to. This was already on our list "before a motor".
2. **A motor: AW1.** Built and tested in Craftax on 20 December (`20261220_aw1_campaign`): it played, well below its teachers.
3. **A teacher it can follow.** The corpus's players know the whole maze, so they walk straight to objects they never saw. No agent can learn that. The player that remembers all it has seen is a fair teacher, and its score is the ceiling of pure imitation.
4. **Longer worlds.** The large maze lasts 4,000 steps; Saccade was trained on 1,000. The first 1,000 steps already separate the players (14.8 against 3.3).

**Cost.** The Craftax motor took 625 updates at 12.4 s with three motors trained at once, about 2 hours. The same amount of demonstrations (2.56 M steps) is about 20 core-hours at the corpus's 28 s a maze.

## What the score would and wouldn't say

- **It would say** whether the memory is good enough to act on, over thousands of steps, from its own looks and moves.
- **It isn't a fair race.** Saccade is given its exact position and depth; the published agents see colour only. Say so next to every number.
- **It doesn't test** hidden rules, a changing world, position errors or dreams.
- **For the rover:** the same chain (an instruction, asking the memory by thing, driving there), and the same check, that a player without memory must fail.
- **For the eye:** the same scene under different instructions, which Craftax never gave (`20261220_aw1_campaign`, conclusion 2).

**Limits.** Scripted players and 24 large mazes. The driver's two settings were chosen on 6 other mazes. "Remembers 64 steps" is not a claim about any published agent's memory, only a comparison of scores.
