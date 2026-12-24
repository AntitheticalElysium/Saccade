# Can Saccade get a Memory Maze score, and would it mean anything?

**For:** the user and Codex, to discuss. 24 December 2026. No model was run or trained.

*Corrected the same evening.* The first table was too low: a hit on the maze's outer wall could mark an open square inside as a wall, and a square counted as searched when only its corner had been seen. Three large mazes scored 4, 24 and 32 because of it. The maps the players draw are now checked against the true ones: no wrong square.

**Short answer.** Yes, with AW1 and one missing piece, asking the memory "where is the thing I'm asked for?". AL1 isn't needed for a score. The large maze is a very good test of memory, the small one a weak one.

## How much of the score is memory?

One scripted driver plays the official game (same mazes, lengths, physics and rewards). Only its memory changes (`players.py`, `table.txt`):

| The player | Small, 9 × 9 (1,000 steps, 48 mazes) | Large, 15 × 15 (4,000 steps, 24 mazes) |
|---|---:|---:|
| Knows the whole maze | 28.0 [26, 30] | 75.3 [70, 81] |
| **Remembers all it has seen** | **26.5** [25, 28] | **71.7** [67, 77] |
| Remembers every object, but walls for 64 steps | — | 52.4 [43, 61] |
| Remembers 256 steps | 26.5 | 51.1 [45, 58] |
| Remembers 64 steps | 19.2 [17, 22] | 14.5 [11, 18] |
| Sees only the present | 7.3 | 8.5 |
| **The teacher** ([teacher.py](../20261224_maze_teacher/teacher.py), 24 mazes each) | **26.6** [25, 29] | **73.4** [69, 78] |
| *Published:* human | 26.4 | 67.7 |
| *Published:* Dreamer; with longer credit; IMPALA (100 M steps) | 28.2; 33.2; 23.4 | 4.1; 5.6; 17.7 |
| *Published, best to date:* R2I, 400 M steps; also learning during the game ([2611.09625](https://arxiv.org/abs/2611.09625)) | 33.7; 33.8 | 42.0; 54.1 |

- **Large maze: four fifths of the score is memory beyond 64 steps.** Remembering everything scores a little above a human. The first published learners score like a player that remembers 64 steps or less, the best one like a player that remembers 256.
- **Where the thing is matters most, the way there matters too:** 14.5 with neither, 52 with every object, 72 with the walls as well.
- **Small maze: mostly driving.** 64 steps already give 72% of the score. Dreamer beats our scripted driver there by driving better.
- The driver isn't perfect: it gets 80 to 86% of the published maximum (34.8 and 87.7).

Published numbers: [Pasukonis et al. 2022](https://arxiv.org/abs/2210.13383), Table 3.

## What Saccade lacks

1. **Asking by thing.** Today the memory answers only for places in the present view. The information is there: a small reader finds 92% of hidden objects in the stored codes ([maze results](../20261222_maze_3d/RESULTS.md)). A motor needs it as a place to go to. This was already on our list "before a motor".
2. **A motor: AW1.** Built and tested in Craftax on 20 December (`20261220_aw1_campaign`): it played, well below its teachers.
3. **A teacher it can follow.** The corpus's players know the whole maze, so they walk straight to objects they never saw. No agent can learn that. The player that remembers all it has seen is a fair teacher, and its score is the ceiling of pure imitation.
4. **Longer worlds.** The large maze lasts 4,000 steps; Saccade was trained on 1,000. The first 1,000 steps already separate the players (15.1 against 4.1).

**Cost.** The Craftax motor took 625 updates at 12.4 s with three motors trained at once, about 2 hours. The lessons need no new games: the teacher labels the corpus we have, 2,880 mazes in about 4 core-hours ([design](../20261224_maze_motor/DESIGN.md)).

## What the score would and wouldn't say

- **It would say** whether the memory is good enough to act on, over thousands of steps, from its own looks and moves.
- **It isn't a fair race.** Saccade is given its exact position and depth; the published agents see colour only. Say so next to every number.
- **It doesn't test** hidden rules, a changing world, position errors or dreams.
- **For the rover:** the same chain (an instruction, asking the memory by thing, driving there), and the same check, that a player without memory must fail.
- **For the eye:** the same scene under different instructions, which Craftax never gave (`20261220_aw1_campaign`, conclusion 2).

**Limits.** Scripted players and 24 large mazes. The driver's two settings were chosen on 6 other mazes. "Remembers 64 steps" is not a claim about any published agent's memory, only a comparison of scores.
