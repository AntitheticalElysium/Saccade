# Pac-Man corpus redesign — evidence and bounded preflight

## Answer

A new corpus is warranted. The old Pac-Man v3 mix was almost the same distribution at training time, and some important lifecycle outcomes were diluted. Craftax's common, well-learned consequences had substantially more exposure than Pac-Man's decisive junctions or long-tail events. Past Craftax controls and current Pac-Man loss pilots show that exposure and diversity do not by themselves establish competence. The new dataset should raise both the number of independent decision histories and their density under the actual optimizer budget.

I proceeded with a new collector pilot, an exact branch and lifecycle-window check, and a rendered loader preview. Every preview seed is fresh. The dataset preview is development-only. Production collection and training are outside this checkpoint in the discussion.

## Craftax comparison

The exact training split at the P1.5 checkpoint has 7,672 episodes and 2,432,119 transitions after the fixed monitor split. The counts below join replayed simulator states to the actual 25.6M-row training trace. Resource increments are successful feasible exposed DO transitions at the corresponding tile, with the required tool when applicable.

| Craftax event | Unique TRAIN transitions | Distinct TRAIN episodes | Actual visits |
|---|---:|---:|---:|
| Wood +1 | 64,952 | 6,671 | 681,902 |
| Stone +1 | 88,495 | 4,750 | 928,734 |
| Coal +1 | 9,727 | 3,398 | 102,137 |
| Iron +1 | 5,981 | 2,249 | 62,755 |
| Diamond +1 | 212 | 187 | 2,208 |
| Health falls | 47,618 | 7,672 | 499,533 |
| Terminal transition | 7,621 | 7,621 | 79,980 |

Wood and stone supplied 26,637 and 36,279 actual visits per million training frames. Pac-Man v2's successful keyed turns when forward remained available supplied 13,213 per million and its fruit captures 1,234 per million. Those tasks have different physical determinants, so they calibrate frequency and independence, not equal sample complexity. Pac-Man has a much higher density of ordinary score events than of these specific consequences.

The Craftax check also exposes the limits of a count argument. With identical training examples, seed and nominal compute, wood 2→3 was 99.3% in F4 and 88.3% in P1.5. Stone 2→3 was 96.7% and 68.3%. Coal 1→2 was 94.5% and 11.7% on 26,829 visits to that one transition class. The F2.1 union experiment independently grew training episodes from 7,672 to 22,267 and transitions from 2.43M to 8.91M at a fixed budget, cutting passes by about 3.7×. It improved table appearance and some interactions; death, damage and first coal/iron remained weak. The useful corpus target is new histories and preserved exposure per important behavior. The matched 4× Pac-Man objective pilot is additional causal evidence that steering improves at fixed data.

[Exact Craftax checks](craftax_coverage.json) · [Matched Craftax generation results](../20261119_p15_increment_audit/RESULTS.md) · [Craftax diversity comparison](../20261105_consequence_trace/F21_READING.md) · [Pac-Man matched dose](../20261206_steering_decision/RESULTS.md).

## Actual old Pac-Man exposure

Both v2 and v3 ended at 12,802,048 observations. I reproduced every stream's lane-by-lane RNG and episode allocation from its own saved configuration. Replay matched the final RNG, queue, UID, current episodes, next frame and retained observations exactly. Full visits were merged with the engine census. The 16 final partial visits per world were replayed separately to verified score, level, lives and phase. These are actual consumed observations, rather than nominal list weights. V1 provides a separate exhaustively replayed corpus census at its two-update cadence. The v2, v3 and pilot comparison uses the six-update cadence.

| Event | Native v2 unique TRAIN | v2 actual visits | v3 actual visits | v3 vs v2 at equal budget |
|---|---:|---:|---:|---:|
| Right-angle heading change | 97,793 | 1,176,203 | 1,197,194 | +1.8% |
| Successful open-junction keyed turn | 14,064 | 169,153 | 179,948 | +6.4% |
| Reversal | 24,463 | 294,210 | 284,172 | −3.4% |
| Stationary active | 76,393 | 919,031 | 1,031,420 | +12.2% |
| Death | 3,441 | 41,388 | 41,212 | −0.4% |
| READY! restart | 2,312 | 27,813 | 23,884 | −14.1% |
| Game over | 1,129 | 13,573 | 11,492 | −15.3% |
| Maze clear | 453 | 5,443 | 4,635 | −14.8% |
| Fruit captured | 1,313 | 15,799 | 15,718 | −0.5% |
| Frightened ghost captured | 2,471 | 29,708 | 29,240 | −1.6% |

V3 pays 1,466,243 observations for branch prefixes and 488,706 for new continuations, or 11.45% and 3.82% of the actual budget. V2 used 1,129 distinct TRAIN games. V3 used those games plus 5,000 short branches from 1,000 roots; the enlarged episode count does not imply 6,129 independent original games. The added suffixes contributed no reversals, READY! restarts, or game overs. Only seven native TRAIN bell captures and zero key captures were available. Ordinary turning was already common, but matched action alternatives, release, and complete event trajectories have substantially weaker coverage.

[Exact historical totals, rates and Craftax denominator](comparison.json) · [Replay source](stream_exposure.py) · [Event rates for all cohorts](pilot_vs_history.csv).

## Redesign preflight

The paired screen uses 24 fresh seed/initial-level families, four real controller policies per family, 96 full games and a fixed six-update observation cadence. The non-reference profiles produce 72 fresh trajectories and 53,874 observations. Their action-heavy profile combines valid available turns, reversals with cooldown and genuine releases. The hazard profile produces actual encounters while preserving restart sequences. The progression profile follows visible fruit and advances through actual levels. No environment state is teleported or spliced. An old-style policy run on the identical seed/level grid is a separate reference, and full release baselines above use the actual old optimizer distribution.

| Rate per M observations | Old v2 actual | Maneuver | Danger | Progression | Pooled three new profiles |
|---|---:|---:|---:|---:|---:|
| Successful open-junction turn | 13,213 | 45,779 | 15,500 | 18,893 | 26,395 |
| Reversal | 22,981 | 65,036 | 19,758 | 29,435 | 37,922 |
| Stationary active | 71,787 | 30,421 | 22,751 | 37,375 | 31,107 |
| Death | 3,233 | 4,253 | 4,856 | 3,468 | 4,102 |
| READY! restart | 2,173 | 2,835 | 3,260 | 2,373 | 2,766 |
| Fruit captured | 1,234 | 1,477 | 1,929 | 1,917 | 1,782 |
| Frightened ghost captured | 2,321 | 1,713 | 1,530 | 3,423 | 2,357 |
| Maze clear | 425 | 177 | 67 | 593 | 316 |
| Game over | 1,060 | 1,418 | 1,597 | 1,095 | 1,336 |

This preflight supports the individual collector roles. Simply pooling them recreates the previous trade-off. The optimistic maximin mixture across these three profiles lifts the least-improved measured endpoint only 1.13×. The promising densities are concentrated in different families. Among the progression games, seven key fruits and two bells were captured. Those small counts show feasibility, with large uncertainty in production rates.

I checked 96 contiguous event windows in six equal positive/control strata, continuing death or clear through actual return to play where appropriate. Windows within a parent trace do not overlap. Seed families can recur across strata. Controls within a pair use separate seeds and the same controller family and length; they are matched negative windows rather than strict same-state counterfactuals. The balanced window strata achieve roughly 6,579 fruits per million in their fruit stratum and 3,552 clears per million in their maze-clear stratum. With an illustrative requirement of at least 60% complete-game observations, combining the measured strata lifts the worst of eight endpoint rates to 1.31× on these pilot means. This is evidence for targeted support. It is not acceptance for production or evidence of a trained effect.

From fresh natural decision histories, 56 of 144 candidate forks pass exact same-start turn/straight replay, including 16 strict perpendicular first steps, across 22 seed families. The median first-step separation is 7.07 px. Candidates must be engine-verified before counting toward action coverage. The rendered preview has 14 balanced windows or fork continuations and 1,234 observations. It loads through the native Saccade stream packer. The two branches share 48 byte-identical factual frames and differ on the first target after the key changes. The 14 episodes are all marked DEV.

[Complete-game pilot](pilot_vs_history.csv) · [Verified event windows and fork yield](support_coverage.json) · [Actual rendered preview checks](preview_checks.json) · [Preview manifest](preview_store/manifest.json).

## Production design and next acceptance step

1. Make the training corpus fully fresh. Collect complete games across separately measured maneuver, encounter, survival/progression, and sparse late-fruit policies. Vary joystick cadence and release while retaining the native six-tick timestep. Preserve periods after a collision and after a clear, the genuine game-over transition, and initial READY-to-play in the next independently reset game. An in-world transition from game over to a new game requires an explicit start condition that the current five-action contract does not have.
2. Add verified same-history action alternatives sampled across geometry, sub-tile position, heading, key timing, ghost threat, stage and game age. Keep a balanced choice at the actual decision frame and enough real aftermath. Keep both event runs and negative/control runs for the lifecycle strata. Use parent seed/fork ancestry for split assignment, so siblings can never cross to DEV or FINAL. Account explicitly for any shared context emitted by the loader.
3. Freeze the coverage goals and policy-family mix before the production wave, then count both unique events and actual emitted events per million at every wave. Count failed legal attempts alongside realized moves. Give the rare fruit types, captures, clears, deaths, proper restarts, and terminal/start states independent quotas. Gate the overall loader-weighted mixture against the historical baseline so improving turns cannot silently dilute the rest again. Increase collection where the measured gaps remain. The current pilot is too small and its least-improved rate too low to claim the requested dense corpus is complete.
4. Test data alone against a frozen reference recipe and fixed compute, with independent matched turns, reversals/releases, and lifecycle events as the primary evaluation. Keep the historical corpora as read-only baselines and regression panels. Preserve a genuinely fresh FINAL cohort. The successful labeled objective probe is evidence for a separate training comparator; it is not part of the collector.

[Plan](PLAN.md) · [Collector telemetry](engine.js) · [Fork/window selection](support_jobs.py) · [Packed preview and loader check](pack_preview.py).
