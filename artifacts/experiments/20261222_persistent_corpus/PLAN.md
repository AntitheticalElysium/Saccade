# The persistent Craftax corpus

**For:** AP1.5, the next AP1. Half its streams are the old single lives, half these worlds (the user, 22 December).

**A world** lasts 2,520 steps and outlives the player. Terrain, plants, laws and time stay. At a death, the body restarts at
home and creatures are cleared. Nothing can be placed on the home cell, so every life starts at the same place.

**Laws.** Eight of them (water, cow and plant food; the thirst, hunger, fatigue and recovery clocks; zombie damage). Each keeps
its standard value in half the worlds, independently of the others. "A second life" therefore never implies "changed rules", and
no two laws go together.

**Players.** The expert with 0, 5, 10 or 25% random actions, in 6, 8, 6 and 4 of every 24 worlds. The first mix copied the
old corpus's players and lost late game: 40% fewer diamonds and about a quarter fewer iron tools than AP1 world 1 met. Later lives start with nothing,
near resources already mined, and clumsy players rarely get past that (`players.txt`). The single-life half already holds the
clumsy and random ones.

**Size.** 86 training batches of 24 worlds (2,064 worlds, 5.2 M steps), then 3 monitor, 6 DEV and 6 FINAL batches. Whole worlds,
equal player shares. 69 GB, in the loader's format, with evaluation labels and the expert's own choice at every step for AW1.

## Coverage of rare events (`coverage.txt`)

How often a run of 25.6 M frames meets each event, AP1.5 against world 1 (single lives only):

| Event | Met, against world 1 | Distinct examples |
|---|---:|---:|
| First diamond | 1.09 | 187 → 656 |
| Iron pickaxe | 0.96 | 1,045 → 3,100 |
| Iron sword | 0.93 | 1,096 → 3,122 |
| First iron | 0.91 | 2,249 → 6,216 |
| Eating a ripe plant | 6.2 | 184 → 4,656 |
| Falling asleep | 0.80 | 23,295 → 53,501 |
| Dying in lava | 0.74 | 122 → 249 |
| Planting a sapling | 0.67 | 4,507 → 7,788 |

The single lives counted are the 7,672 trained on (Codex's correction: the first table included the 397 held out for the monitor).
The last three are the ones to watch in S1: seen less often, though from more different examples.
