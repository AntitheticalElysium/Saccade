# AP1-P4 checkpoint review

Both final checkpoints remain frozen. The checks use CPU inference and standalone factual readouts. The v2 model uses its native clean record, and v4 uses its capped record throughout the warm history and sampler. No training job or display module was modified.

## Steering and held commands

Recomputed from the saved paired v4 DEV tracks, two draws at each of 100 exact engine roots. V2 and v4 turn correctly on 103 and 102 of 200 instructed turns. They turn incorrectly on 47 and 29 of 200 straight commands. The paired difference in false turns is −9.0 percentage points [−16.5, −2.0]. Both commands are correct in 42 and 53 pairs, +5.5 points [−2.0, +13.0]. Intervals resample roots and keep both draws together.

On the historical held-key check, v2 and v4 get 10 and 14 of 66 reversals and 48 and 46 of 62 releases. Paired differences are +6.1 points [−6.1, +18.2] for reversal and −3.2 [−16.1, +9.7] for release. This panel is the previously opened v2-corpus FINAL check. The fresh v4 FINAL panel remains sealed.

[Steering re-score](steering.json) · [Held commands](held.json) · [Original v4 judge](../20261206_ap1_pacman_v4/RESULTS.md).

## Exact event reward

The comparison uses identical recorded histories and actions from the fresh v4 DEV complete episodes and one generated sample per root. The packed action, reward, and phase tapes were checked against the collector's engine ledger. Each world uses its own native outcome head. Correct means the modal reward bin matches the engine score change. Each row is a separate cohort. Bell and key captures can also occur in the general fruit row.

| Event | Correct on generated frames, v2 → v4 | Correct on actual input, v2 → v4 |
|---|---:|---:|
| Pellet, +10 | 13/16 → 15/16 | 13/16 → 15/16 |
| Active play, no score change | 15/16 → 13/16 | 15/16 → 14/16 |
| Energizer, +50 | 13/16 → 14/16 | 15/16 → 16/16 |
| Fruit capture, any | 5/16 → 10/16 | 6/16 → 9/16 |
| Bell capture, +3000 | 0/12 → 3/12 | 0/12 → 3/12 |
| Key capture, +5000 | 0/9 → 7/9 | 0/9 → 7/9 |
| Fruit timeout, +0 | 7/7 → 7/7 | 7/7 → 7/7 |

The reward readout after fruit capture improves on these roots, especially for the key. The ordinary pellet reward is already frequent. The pellet gain and the decrease on no-score controls have wide intervals. Timeout reward is zero and supplies no visual evidence of disappearance. The extra-life cohort measures the score on those frames and cannot certify the extra-life transition.

[Reward trace](reward_events.json) · [Paired reward summary](reward_summary.json).

## Visible phases, maze and fruit

The direct comparison uses matched previously opened v2 DEV roots, 96 factual observations, the recorded command and two matched sampler draws. Per-checkpoint phase, lives, fruit and pellet readouts use the same fitting examples and model family. They were trained only to score factual tokens. The named and frightened ghost readouts use each checkpoint's existing fit.

| Readout | v2 | v4 |
|---|---:|---:|
| READY at the exact restart frame | 25/48 | 2/48 |
| READY eight frames early | 8/48 | 1/48 |
| Game over at the exact frame | 7/48 | 0/48 |
| Game over four frames early | 7/48 | 0/48 |
| Termination probability above 0.5 at game over, generated percept | 11/48 | 0/48 |
| Termination probability above 0.5 at game over, factual percept | 24/24 | 23/24 |

Both readers recognize every factual READY and game-over boundary in these cohorts. V4's on-time READY rate falls by 47.9 percentage points [−62.5, −33.3], against a 14.6-point reduction in early READY calls. V2's terminal readout fires nearly as often early as on time. V4 rarely emits a terminal frame or a terminal decision even at the true boundary. With the engine reward supplied in both arms, mean termination probability on the generated frame drops from 23.1% to 1.1%. The factual frame drives it to 99.8% and 96.0%, respectively. These tests score the first generated frame. They leave the timing distribution of a long free-running dream unresolved.

At matched training budgets, P4 preserves exact restart coverage (27,813 → 28,050) and increases the distinct physical count with the death onset present (2,312 → 3,141). The actual schedule draws fewer complete death-to-READY sequences (27,813 → 20,123). This supplies a specific exposure explanation to test. The corpus and record changed together.

[Exposure audit](../20261206_pacman_failure_localization/RESULTS.md#the-training-mix-and-remaining-visual-behavior).

The visible fruit first appears in 1/48 v2 and 2/48 v4 draws, despite a factual floor of 24/24 for both. Visible blue ghosts appear at fright onset in 32/48 and 31/48 draws with the same factual floor. At the first clearly non-blue frame after a frightened interval, the dreams still show blue in 17/22 and 18/22 draws. Both factual readers correctly report no blue on all 11 offset frames. These reads measure visible state transitions under real history.

The life-count reader recovers the actual count on all 24 factual READY frames for both worlds. At the on-time generated boundary it gets 20/48 for v2 and 0/48 for v4. The immediate death, maze-clear and resume probes have low factual phase ceilings and cannot qualify those transitions. Fruit disappearance has a low factual ceiling too, with only 7/24 frames recognized as fruit absent by either reader.

In the 24 pellet-play roots, the board agrees with the factual visible sites on 97.01% of v2 predictions and 96.29% of v4 predictions. The paired change is −0.72 points [−1.06, −0.41]. The factual ceiling is 98.3% for both. There are only two clearly visible individual removals at the scored boundary and neither factual reader identifies them. The board metric predominantly measures already-established pellet state.

[Phase and pellet summary](summary.json) · [v2 event traces](events_v2.json) · [v4 event traces](events_v4.json).
