# AP1-P4: results (12-07 morning)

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

## Steering: Codex's sealed v4 DEV panel (`panel_v4.py`)

**Method:**
- 100 matched roots, the same 48 real frames before the decision.
- Two native draws per root at the panel's seeds. v4 dreams with the capped law (its record read from the warm-up's
  own context draws).
- **Readers:** Pac-Man's tracker refitted on v4 the way v2's was fitted (`readers_v4.py`: the world test's
  `fit_tracker` on the same 74,148 frames).
  - DEV: found on 99.1% of frames where he is present, median 0.64 px (v2's 0.75 px).
  - A first refit with the state display's quick fit had a factual floor of only 64/100. It was set aside
    (`run/judge/firstfit_*`).
- **Pairing:** against v2's saved tracks, root by root.

| | v2 | v4 |
|---|---|---|
| Both commands right (two draws) | 25, 17 | 29, 24 |
| Turn key: turned | 51, 52 | 51, 51 |
| Turn key: went straight | 24, 20 | 21, 20 |
| Straight key: went straight | 54, 48 | 64, 53 |
| Straight key: turned | 25, 22 | 13, 16 |
| First-step speed, turn / straight | 1.09–1.05 / 0.83–0.75 | 0.90–0.97 / 0.79–0.80 |
| Factual floor (reader on the real frames) | 89 | 90 |

**Paired, both commands per root (mean of the two draws):** +0.055 [−0.020, +0.125].

**Reading:**
- v4 does not fix steering. It turns when told to exactly as often as v2 (51%).
- What improved is fewer false turns under the straight key. That fits the forks' balanced straight continuations.
- This matches the culprit work: more and better-balanced decisions do not sharpen the key's effect; reweighting the
  loss does.

## The cap's own target: named ghosts while self-fed (`ghost_guard.py`)

**Method:**
- Codex's 24 open-play roots (v2-corpus DEV).
- Each world is warmed through its own dream session (v4: `session.py`), then 16 frames self-fed with the recorded
  keys.
- Ghosts are read by each world's own refitted reader (`ghosts_v4.py`: the 12-05 fit on v4's tokens; calibration
  misses about 0.2%).

| | v2 | v4 |
|---|---|---|
| First-frame misses | 17.2% | 12.7% |
| Late misses (frames 8–15) | 33.5% | 39.2% |
| Flicker per frame (factual frames 0.036 / 0.047) | 0.558 | 0.550 |

**Paired v4 − v2:**
- late-miss rate +0.046 [−0.053, +0.166];
- flicker −0.008 [−0.133, +0.117].

**Reading:**
- The 1/16 record did not reduce sustained ghost loss in self-fed dreams.
- The v2 figures reproduce Codex's own guard (31.5% late, 0.517 flicker) by a different route.

**Not measured:** reversal and release, READY! / death / frightened events (they need the phase reader refitted on
v4), and longer horizons.
