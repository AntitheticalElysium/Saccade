# Are the destination and the body really different ways to look up walls?

One of the arguments for allowing a query to name a region between agent and target comes from way.py. A corridor of radius three across the maze resolves 87.8% of the teacher's disagreements with its short history, a disk at the body 12.0%. A corridor covers many more cells. This additional test checks the spatial argument holding cost fixed. It is a control on the scripted planner and never a modification to Saccade.

Replay all 120 held-out large mazes with the earlier camera, ray casts, contacts and goals, no rendering. Require the same number of eligible decisions, the same full or short teacher disagreements and the same judgments at radius three for each row as the original. Limit the set of old walls searched in two ways.

* Fix a **cell budget** to the number of cells within three squares of the body, including cells that yield no old wall. For the line, search in order of distance to the line, breaking ties by distance to the body. Compare with the disk, distance to the target, and a line of identical length turned 90 degrees. Also compare at 32 cells and 64 cells with ties fixed in grid order.
* Fix a **returned-wall budget** of 4 or 8 previously observed, older walls. Compare the same location preferences with that budget. These compare an index of the occupied support alone. The agent does not currently get such an index.

Use the teacher with the true goal already known in all conditions. Give the cost on decisions the short teacher got right as well as its errors. Pair differences by maze. Include the first two positions of the sampled time sequence as controls only if the earlier calculation can be reproduced. This is an interpretive comparison over horizons already inspected. A useful corridor could justify allowing a learned motor's provisional answer to guide another request. It would not justify hard-coding a corridor into the memory.

## Result

All 47,847 source decisions in the 120 large probe mazes reproduced, including the 3,375 for which the recent-only and full planner issued different commands. The earlier radius-three comparison was heavily affected by budget. Among these 3,375 cases the disk around the body covered 25.45 grid squares on average and returned 0.88 walls it had seen earlier but had not seen in the last 64 steps. The corridor covered 72.81 squares and returned 11.94 such walls. It reached nearly three times as many cells and returned about thirteen times as much old wall information. These are counts of the planner’s already observed grid evidence.

| Same information budget, history-sensitive cases | Body | Corridor | Goal | Turned 90° |
|---|---:|---:|---:|---:|
| Radius 3, original unmatched | 12.0% | 87.8% | — | — |
| Match the disk’s cell count | 12.0% | 39.0% | **45.9%** | 6.5% |
| 32 cells | 19.4% | 49.3% | **55.1%** | 11.2% |
| 64 cells | 47.2% | **81.6%** | 74.1% | 33.5% |
| Four old walls | 36.7% | **46.4%** | 34.3% | 24.6% |
| Eight old walls | 56.0% | **70.2%** | 53.1% | 43.0% |

At the exact same number of cells as the original disk, the advantage of the corridor over the body is +27.0 [23.8, 30.6] points. With that budget the goal itself beats the corridor by 6.9 [4.2, 9.8]. With 64 cells the corridor wins against the goal by 7.5 [5.3, 9.9]. On **all** decisions, the advantage of equal disk-budget corridor over body is +1.58 [1.34, 1.84] points. At eight old walls it is +0.93 [0.65, 1.22].

I would keep the ability to ask about a **place inferred by an earlier answer**. These results argue against automatically centering every query on the current body. They do not establish a hard-wired corridor, the best number of questions, a need for an overhead camera, or that the existing motor can follow a path. This scripted computation has a target location and a planner available to every arm.

[CPU control](wall_budget.py) · [Comparison](wall_budget.json)
