# Fresh Pac-Man corpus

The release is complete at `artifacts/pacman_support_v4`. Its 156 lossless shards contain 2,240,743 observations over 32,510 episodes. Packing checked 12,220 replayed anchors for byte identity and decoded all four splits through Saccade's native stream loader at both chunk lengths. A second pass through the packed data verified the full stored prefix and distinct decision commands of every matched pair, with disjoint ancestry across splits. The experiment directory holds the collection code, coverage targets, selection, and exact event ledger.

[Corpus manifest](../../pacman_support_v4/manifest.json) · [Native loader verification](../../pacman_support_v4/loader_verification.json) · [Packed pair integrity](../../pacman_support_v4/pair_integrity.json) · [Loader configuration](../../pacman_support_v4/loader_options.json).

## Collection

The collector runs the existing engine and renderer at the same six engine updates per observation as v2 and v3. All training jobs use fresh seeds. Complete trajectories provide ordinary progression, while independent positive and control windows provide rare outcomes. Exact fork pairs share the same factual history and differ in the actual command at the decision frame. Every emitted copy of a shared prefix counts toward the density denominator.

| Wave | Source games | Observations | Purpose |
|---|---:|---:|---|
| Calibration | 360 | 316,710 | Verify collection, engine replay, and achievable event rates. Excluded from the release store |
| TRAIN wave 1 | 6,400 | 5,601,763 | Complete games, steering alternatives, and lifecycle support |
| TRAIN wave 2 | 1,000 | 849,227 | Actual fruit expiry and death-to-READY restarts |
| TRAIN wave 3 | 2,400 | 1,346,478 | More open-junction decisions and restart footage |
| TRAIN wave 4 | 800 | 639,048 | Restore explicit joystick-release coverage |
| TRAIN wave 5 | 1,800 | 1,277,028 | Preserve the range of real sustained releases |

The original gate levels were held fixed. A 70%-scale preflight exposed gaps in the draft support mixture. At full scale the first two waves could not jointly meet steering, terminal/restart density, and volume. The third wave added source footage where the miss was measured. Integer selection preserves whole packets because fractional episodes have no training interpretation.

A subsequent action audit found that the first passing mix had only about 1.28% no-key observations while v3 emitted 2.42%. The fourth wave contains 68,747 no-key observations and 19,436 separate no-key runs. After correcting the totals, the action tapes still showed only 185 runs of six or more observations in the physical selection. The fifth wave exercises sustained release during engine play. The final audit checks observation and onset counts, no-key use during active play, and four duration thresholds. The audit uses the old action tapes from the exact checkpoint stream order; it counts longer runs only when the necessary command history is actually present in the new clip.

At a fork, the engine verifies distinct first responses and independently re-renders the preceding frame on both paths. A strict fork also requires near-perpendicular first motion. Most fork clips retain 12 real observations of history and up to eight continuation observations. The longer witness cohort and the complete trajectories retain longer history. The evaluator's matched roots keep 48 historical observations. DEV and FINAL use separate parent seeds and were excluded from the mix selection.

## Sealed selection and emitted schedule

The sealed selection passes the original gates and the additional action checks. It uses 2,000,026 TRAIN observations from 6,081 fresh parent games, including 1,219,836 observations from 1,436 complete games. The 12,000 exact matched decisions include 6,353 strict perpendicular ones, 1,835 parent games, and 216 distinct geometries. Complete games account for 61.0% of the selection and the emitted schedule. Matched branches occupy 25.1% of emitted observations, including duplicated factual prefixes.

| Cohort | Observations | Episodes | Exact matched roots | Strict roots |
|---|---:|---:|---:|---:|
| TRAIN | 2,000,026 | 31,818 | 12,000 | 6,353 |
| Monitor | 29,739 | 32 | — | — |
| DEV | 97,566 | 300 | 100 | 97 |
| FINAL | 113,412 | 360 | 120 | 118 |

| Event | v2 emitted | v3 emitted | New emitted | New distinct evidence |
|---|---:|---:|---:|---:|
| Successful keyed open-junction turn | 169,153 | 179,948 | 511,426 | 71,399 |
| Reversal | 294,210 | 284,172 | 593,016 | 81,298 |
| Any right-angle change | 1,176,203 | 1,197,194 | 1,508,780 | 209,202 |
| No-key observation | 234,284 | 309,691 | 508,671 | 75,187 |
| No-key observation during play | 158,350 | 233,877 | 503,570 | 74,395 |
| Onset of a no-key run | 30,122 | 25,524 | 80,788 | 11,556 |
| No-key run reaches six observations | 21,026 | 25,546 | 26,840 | 4,166 |
| No-key run reaches twelve observations | 4,256 | 10,012 | 12,481 | 1,935 |
| No-key run reaches fifteen observations | 732 | 6,787 | 7,158 | 1,110 |
| No-key run reaches seventeen observations | 468 | 426 | 4,053 | 626 |
| Death-to-READY restart | 27,813 | 23,884 | 28,050 | 4,380 |
| Game over | 13,573 | 11,492 | 13,683 | 2,138 |
| Maze clear | 5,443 | 4,635 | 5,573 | 874 |
| Any fruit capture | 15,799 | 15,718 | 18,695 | 2,689 |
| Bell capture | 84 | 103 | 1,189 | 175 |
| Key capture | 0 | 0 | 1,538 | 215 |
| Fourth frightened ghost capture | 132 | 112 | 532 | 78 |
| Player tunnel wrap | 7,872 | 9,758 | 10,264 | 1,499 |

Emitted counts use the same 12,802,048-observation budget, seed-1 ordering logic, and 64-/256-step schedule. Rows include complete games, clips and fork histories. The distinct evidence column counts factual overlaps once and counts the replay-verified alternative suffixes separately. The first selection exceeded the physical tunnel-wrap target, yet reproduced only 9,680 wraps in that schedule. Keeping the floor unchanged and adding selection margin brought the final emitted count to 10,264. The closest positive floor is apple capture, 0.22% above the higher old rate. Secondary replays at seeds 2–5 also clear every positive rate floor.

The final TRAIN reward range is 0 to +5,000, within the existing v2 reward support. The corpus stores the exact engine score increment. The solver allocates some launches directly to later real levels to obtain diverse fruit and high-level dynamics, while progression inside each episode remains continuous.

[Exact per-event comparison](event_comparison.csv) · [Raw rates by wave and controller family](wave_comparison.csv) · [Physical and emitted coverage audit](run/training_audit.json) · [Secondary stream seeds](run/secondary_schedule_seeds.json) · [Final integer mix](run/selected_duration_report.json) · [Old release-duration counts](release_duration_reference.json).

Coverage establishes that the consequences are in the data at useful frequency. A fixed-budget train and independent paired evaluation are needed to measure whether Saccade learns them. A game-over transition ends the episode. The next game is an actual reset through the existing action contract.

[Predeclared targets](COVERAGE.md) · [Older optimizer exposure and Craftax comparison](../20261206_pacman_redesign/RESULTS.md).
