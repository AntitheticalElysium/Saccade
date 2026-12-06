# AP1-P4: run readings (12-07 morning; not yet judged)

**The run:**
- Unit `saccade-ap1p-v4`, 12-06 19:40 → 12-07 06:34 (10 h 54 min), one start, no restarts, no errors in the log.
- 12,802,048 frames; ckpt_01..10 in `run/world`.
- Host memory peak 16.3 GB, under MemoryMax 18 GB with little margin.

**The monitor:** G1 on v4's own monitor split, with the arm's capped-record law. It does not compare with v2's
numbers (a different split).

| Checkpoint | Frames | G1 | Periphery effective rank |
|---|---|---|---|
| 1 | 1.28 M | 0.006677 | 3.89 |
| 2 | 2.56 M | 0.005148 | 5.77 |
| 3 | 3.84 M | 0.003484 | 6.18 |
| 4 | 5.12 M | 0.002647 | 6.22 |
| 5 | 6.40 M | 0.002203 | 6.34 |
| 6 | 7.68 M | 0.002018 | 6.36 |
| 7 | 8.96 M | 0.001905 | 6.37 |
| 8 | 10.24 M | 0.001864 | 6.39 |
| 9 | 11.52 M | 0.001827 | 6.40 |
| 10 | 12.80 M | 0.001805 | 6.40 |

**Reading:** G1 is still falling at the end (−1.2% over the last checkpoint) as the learning rate reaches its floor.
v2's monitor was flat over its last three checkpoints.

**Not yet measured:** everything in PLAN.md's "Judging". That means the v4 DEV panel against v2 and the guards. Run
them through `session.py`, with readers refitted on v4.
