# Demo display audit on frozen AP1-P v2

The legacy display joins 81 independent predictions of mean RGB pixels and replaces the nine cells in the current foveal window. On factual v1 inputs it draws the player within 8 px on 16–20% of frames, depending on gaze, and the correct score on 1.4%. A wider head reduced pixel error 47% while reaching only 29% of accurately positioned players. In the separate v2 factual-token tracker, the player is found on 99.05% of visible frames, with 0.62 px median error when found. The v2 token reader also detects frightened ghosts with 97.38% factual recall. This establishes a useful source for position and mode, with per-ghost identity, direction and animation still to validate on the candidate checkpoint.

[Display code](../20261204_ap1p_world_test/dream.py#L51) · [V1 display and width tests](../20261204_ap1p_world_test/RESULTS.md) · [V2 factual tracker](../20261204_ap1_pacman_v2/run/diagnose/readers.json).

## Reset cue independent of RGB decoding

CPU-only. Fit on 70 TRAIN episodes, calibrate on another 18, and check 155,907 factual frames from 167 DEV episodes. Both readiness probes recall all 23,179 factual ready frames. False-positive rates on other factual frames are 0.54% for central tokens and 0.38% for the whole grid. Each row reuses the same free-running v2 sequences and 67-frame horizon. Separate windows can belong to the same episode.

| Reader | In 80 pre-death starts, once / twice in a row | In 302 factual no-death controls, once / twice in a row | In the factual ready window, of 80 |
|---|---:|---:|---:|
| Original RGB detector | 12 / 10 | 7 / 6 | 12 |
| Central periphery tokens | 15 / 13 | 20 / 13 | 13 |
| Whole-grid periphery tokens | 15 / 13 | 14 / 11 | 13 |

The ready phase occurs in all 80 factual death windows. The new readers see it in only a few more dreams than the original detector. This puts a limit on what changing the display alone can achieve under the tested readouts. These branches start before the factual death. After divergence, the dream can avoid that collision or can suffer its own in a control. These tests do not estimate reset probability given an actual dreamed death. That requires tracking dreamed contacts, lives, phase and continuity through the same event.

## Score readout

A shallow periphery reader recovers the exact score on 11.56% of 148,886 nonzero-score frames, with a 270-point median absolute error. On 41,870 score-changing frames it is exact on 10.72%. On 10,178 frames with scores outside the probe’s fit set it is exact on 3. Older pixel results and this v2 probe come from different checkpoints and should not be interpreted as a matched comparison. The corpus labels are the game's exact score changes, with terminal sums checked against metadata for all 255 episodes used.

The v2 reward head is a feasible source for the displayed increment. With the **correct** bin supplied, the stored bin value rounded to integer points is exact on 41,867 of 41,870 scoring transitions. No two DEV increment values share a bin. This checks representability. The runtime still has to predict the right bin and agree with the rest of the generated scene. A scoreboard would accumulate the model’s committed outcomes, using the same event as the visible frame, after checking that these events agree under self-feeding.

## Proposed integration

Fit a display readout with the world frozen. Take the committed full grid and available foveal features, and read visible position, presence, mode and persistent occupancy in shared screen coordinates. Validate each field on held-out factual and generated windows. Compose a single stable frame with original or authorized visual assets. Give the renderer and the player a one-way interface to the model’s committed state. At fixed keys and seed, the generated tokens and committed outcomes must be identical with the display on and off. The reference engine is for tests. Keep the legacy perceptual heads on their existing pathway.

Then evaluate out-of-sample steering with the exact engine branches, event coherence through the world’s own pellet, frightened, death and reset transitions, and a minute of real input through the live loop. Measure end-to-end input-to-display latency. AP1-P v1 at K=4 previously measured 109 ms median and 115 ms p95 per frame including host display copy. A 60-update/s presentation of v2’s six-update frames allows 100 ms per world step on average. That timing does not establish performance for the persistent-context candidate.

[Reader code](probes.py) · [Exact counts](probes.json) · [Previous timing](../20261204_ap1p_world_test/run/fps.json) · [Persistent-context run contract](../20261205_pacman_canonical/RESULTS.md#persistent-shared-context-from-initialization).
