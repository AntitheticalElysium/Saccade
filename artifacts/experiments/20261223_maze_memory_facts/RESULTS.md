# What must the memory be told about each sighting? The direction, above all

**For:** the user and Codex. 23 December 2026. Question, controls and decisions were written first ([PLAN.md](PLAN.md)). Small readers on colours, fitted on 240 trial mazes and tested on 240 others, three seeds. No Saccade model.

Share of the colour's variation recalled, on **17,598 long returns** (out of view for 65 steps or more) in 240 mazes:

| The reader is told | All long returns | A similar view exists | Seen from other directions only |
|---|---:|---:|---:|
| age, distances, place in the patch (the arm until now) | 35.8% | 41.4% | 20.3% |
| **and the direction it was seen from** | **45.7%** | **51.8%** | **28.5%** |
| the same directions, shuffled among the sightings | 36.8% | 41.6% | 23.6% |
| direction, and the answer carried into the present view | 46.6% | 53.0% | 28.8% |
| direction, carried by another patch's shift and scale | 45.0% | 51.1% | 28.1% |
| direction, each sighting carried before averaging | 46.8% | 53.3% | 28.9% |

| Planned comparison, long returns | Points [95%] | Its bar |
|---|---:|---|
| Direction, against the reader without it | **+9.8** [8.3, 11.5] | passed |
| Direction, against its shuffled copy | **+8.8** [7.4, 10.3] | passed |
| Carrying, against copying | **+1.0** [0.7, 1.3] | passed, small |
| Carrying, against the wrong shift and scale | **+1.6** [1.3, 1.9] | passed |
| Carrying each sighting, against once after pooling | +0.2 [0.1, 0.3] | once is enough |

- **Direction goes in.** It is the largest effect we have measured on the reader, on every group of cells and seed (+9.4 to +10.4). It is two numbers per sighting.
- **Carrying goes in too, by the rule written beforehand, but it is a tenth of the size** on long returns. It matters more for places just seen (+3.1), which recent frames already handle. If it proves costly in the kernel, it is the one to drop.
- **On places seen only from other directions, carrying does nothing** (+0.3 [−0.2, 0.8]), as the plan expected: a 3 × 3 patch of colours can't be turned. Choosing better still helps there (+8.2). The rest must come from Saccade's own codes, and only the pilot can show it.

**Against Codex's corrected numbers** (624 cells: direction +3.5 [−0.7, 8.0], carrying +3.7 [2.2, 5.1]): the direction is settled by 28 times the cells. The carrying is smaller here. Different mazes, no painted border, all cells of the screen rather than the inner ones, 240 fitting mazes
rather than 48.

**What this doesn't say:** how much a trained Saccade gains. Its codes hold more than colour, and its reader also matches content.

**Checks** (`check.py`): the pooling equals the encoder's; addresses equal the arm's (1,035 points, no cell differs); labels agree with the frozen judge's on 96% of long returns both ways.
