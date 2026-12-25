# What evidence can teach spatial revision?

17 December 2026 · design review after [Phase 1](../20261217_phase1_evidence/RESULTS.md) · [proposal](DESIGN.md) · [sources](RESEARCH.md) · [reproduction](REPRODUCE.md)

**Keep persistent Classic and the agreed law variants for the first test.** There is natural support for changes beyond the agent's immediate manipulation, including changes that can be tested from a viewpoint with contradictory old evidence. There is a serious shortcut in the proposed change-versus-obstruction comparison. We can test first on real trajectories with separate controls. A fully crossed causal test will require a separate evaluation fixture. This investigation replayed existing action tapes and measured observations. It trained no model and made no Phase 2 intervention.

## Denominators

- Original AP1 DEV has 1,009 independent episodes, 304,898 transitions. We checked every observation, including the last, against S1's terrain masks.
- We also replayed 512 corrected persistent worlds twice, standard laws and the existing three-yield variant. Each condition has 128 trajectories for each of four players, each 5,000 actions long. The two conditions share initial seeds. This is 5.12M action steps across both conditions. Saved positions, facing positions, post-step positions, death masks, achievement totals, food and drink match at every step.
- Counts are raw, from equal numbers of worlds per player. Percentages for persistent panels give the four players their original shares of **transitions**, 53.15%, 21.51%, 14.17%, 11.17%. They are ratios of weighted counts. DEV is the empirical recorded mix. Intervals where given are descriptive world-level percentile intervals. The two settings share maps, so don't add their worlds together as independent evidence.
- A clear sighting refers to in-bounds ground away from the body without an entity over it. It does not guarantee perceptual legibility. An archived return follows a gap of >8 steps since the last clear sighting. A return *after a witnessed change* must agree with that earlier sighting, which must belong to a run of observations that followed a different clear terrain. Each change is identified by world, location and first clear step of that new run. Repeated returns and distinct changes are reported separately. Persistent counts use pre-action observations including respawn and exclude the separate terminal image of a dying body. Terminal writes still belong in the future collector.
- This is a design sample. These trajectories are unsuitable for future confirmatory testing. Use fresh world seeds across all variants of any held-out map.

## 1. Which parts of Claude's diagnosis hold?

**Newest as an alternative.** In the [original Phase 1 results](../20261217_phase1_evidence/effects.json), 88.27% is the **last clear projected observation**. That arm used the evaluator's visibility flag. The last geometrically present observation including obstructions gave 87.94% on the changed set. The newest eligible viewpoint through the regression gave 82.46%. These three require different information. Stable controls exist for the first and third. The last geometrically visible arm has no paired stable score.

Combining the last-clear effects on changed and stable controls with the 2,434/35,481 mix among S1 returns that agree with the last sighting gives −1.25 and −0.38 points. Break-even prevalence is 19.55% and 11.28%, respectively. This reproduces the arithmetic. The stable controls came from the same frames as changed sites, so these numbers are *transport scenarios*. The direct effect on a representative stable sample remains unmeasured. Even the favorable rule with clear labels can harm compatible observations. For scale, a gain of 8 points on 10.3% of returns would afford about 0.92 points of loss on the remaining 89.7% before erasing its benefit, ignoring other cohorts. This is arithmetic, not an acceptable safety margin.

**What order means.** The [writer](../../../saccade/model.py#L862) uses an entire pose key and one scalar per frame per store. With fixed keys, values and weights, the ridge objective combines all observations independent of order. The whole world is order-sensitive through how it generates representations and scores age. Per-pose forgetting can be partial. The limitation is the inability of that one scalar to independently revise several parts of one view. Even a good per-pose correction leaves the other poses with conflicting content. Phase 1 identified where the answer can be repaired. It did not prove the timing of the repair.

**Self-caused changes.** The prior Phase 1 panel has 300/310 and 254/256 consecutive changes, or 97.9% combined. In the complete AP1 DEV histories, 97.12% of the 23,617 archived returns after changes follow a consecutive clear edit aligned with a command on the relevant location. A consecutive clear change by itself does not identify the cause.

## 2. Persistence gives us a stronger test

| Empirical measure | Original DEV | Persistent standard | Persistent three yields |
|---|---:|---:|---:|
| Archived returns, raw | 353,023 | 6,515,607 | 6,737,161 |
| Of which after witnessed changes, raw | 23,617 | 628,788 | 650,143 |
| Distinct observed change events followed by such returns | 12,474 | 80,319 | 80,107 |
| Share of archived returns after witnessed change | 6.69% | 10.30% | 10.30% |
| Of those, direct command-aligned edits | 97.12% | 92.63% | 92.75% |
| Plant ripening or workstation destruction signature | 1.51% | 5.81% | 5.83% |
| Other, left ambiguous | 1.36% | 1.56% | 1.42% |
| Different viewpoint from the observation of change | 97.73% | 98.01% | 98.18% |
| No prior clear updated view from the returning pose | 58.93% | 36.22% | 35.68% |
| Returning pose had a clear, different previous state | 9.54% | 12.09% | 11.99% |
| Only one clear sighting of the new state before return | 2.37% | 0.44% | 0.33% |

The broad signatures classify successive clear sightings of plant → ripe plant and table or furnace → path. Across a gap other changes may have intervened. The strict panel below eliminates that ambiguity. Growing a plant may follow planting it, and a projectile may be a consequence of provoking a skeleton. These are changes without **immediate** manipulation, not randomized exogenous causes.

**The better test of transfer is a viewpoint whose last clear evidence disagrees.** In the three-yield panel, 53.17% [52.09, 54.20] of distinct changes with a later return had at least one such return. On first returns alone, 28.85% [28.19, 29.48] qualify. An ordinary viewpoint change can be easy if that view also saw the change. The strict comparison localizes conflict with prior sighting history, independent of whether the trained router would in fact select it.

## 3. Can an agent solve the test by using its command?

For the strict passive panel require an observed change on two consecutive clear steps in one life, a plant ripening or a table/furnace disappearing to path, no DO or placement command anywhere in that transition, and a later archived return. The game applies these changes in the arrow and plant updates. A moving creature can temporarily cover walkable terrain. We checked the interaction and placement functions, the solid block list, projectile update and plant clock in the installed Classic source.

| Distinct strict passive changes with a later return | Original DEV | Standard | Three yields |
|---|---:|---:|---:|
| All | 130 | 2,750 | 2,789 |
| Worlds with at least one | 84 | 505 | 508 |
| Ripening | 0 | 982 | 1,015 |
| Destruction | 130 | 1,768 | 1,774 |
| Has a later return from a different viewpoint | 126 | 2,717 | 2,753 |
| Has a return to a viewpoint with contradictory clear evidence | 41 | 1,877 | 1,956 |
| Has a later return in another life | 0 | 2,475 | 2,524 |
| One clear new sighting and return from a different viewpoint | 4 | 90 | 113 |

On the three-yield panel, 1,956 conflicting-view events span 491 worlds. The passive panel supplies about **1,082 [1,029, 1,138] distinct events per million steps** at the desired player mix. It is compositionally uneven. Of 1,015 passive ripenings, 749 are in random-player worlds and just 20 in the 10%-noise worlds. Analyze the two event types and players separately.

**A hidden confound.** Across the 512 three-yield worlds there were 1,036,780 temporary obstruction onsets under non-manipulation commands. A clear location was covered by an entity the next step and its next clear sighting in that life agreed with the original. Exactly **zero** started from a plant, table or furnace. The same was true of 1,027,333 standard-law onsets. All three prior types are solid in Classic. In the proposed passive-change versus obstruction contrast, the previous terrain type alone separates the classes in the data. This is a statement about available information, not a trained classifier. It is also why a control made entirely of unobstructed empty grass would be misleading.

**Natural controls still exist.** The following are maximum disjoint record counts within each listed matching key, before matching delay, illumination or other nuisance variables. Pairs can share a later prediction target or a world. They are opportunities for comparisons, not independent causal forks.

| Matched source records with a subsequent archived return | Standard | Three yields |
|---|---:|---:|
| Passive change vs stable confirmation, same world, place, prior terrain and command | 2,164 | 2,241 |
| Successful vs ineffective manipulation, same world, place, prior terrain and command | 1,173 | 1,178 |
| Successful manipulation vs temporary obstruction, same world, prior terrain and aimed command | 1,425 | 1,420 |
| Also require the same place | 22 | 20 |
| Same world, prior terrain and aimed command, no intervening clear confirmations before the gap | 0 | 1 |
| Same single-sighting constraint and same place | 0 | 0 |

A command toward a target is evidence about its new state, never a guarantee. As one raw example in the three-yield sample, DO aimed at a clearly visible stone followed by a clear view one step later changed it 37,938 times and left it unchanged 12,456 times. These include attempts without the required tool. There were 6,387 changes and 33,228 no-changes after PLACE_TABLE aimed at grass. These immediate counts have no later-return requirement. Equipment or prior context could explain many of them.

**Decision.** Keep the natural positive, negative, occlusion and stale-view panels separate. Score one first return per event as well as occupancy-weighted totals. Reserve a small matched observation challenge for testing whether adverse visibility is treated differently from real changes. It belongs in evaluation only. The ordinary corpus does not identify the full interaction even with 5.12M transitions.

## 4. Capacity must be part of the experiment

The current four banks each have 256 feature dimensions. Count distinct camera poses at least five steps old. This is an exposure diagnostic. It does not measure effective rank, the amount of independent content, or whether the world can actually resolve a pose. Hazards in sensed motion make correct relocalization a separate requirement.

| Share of archived returns by earlier pose load | Original DEV | Standard | Three yields |
|---|---:|---:|---:|
| Above 256 | 11.13% | 82.25% | 83.97% |
| Above 512 | 0.40% | 57.25% | 60.01% |
| Above 1,024 | 0% | 9.49% | 13.78% |
| Above 256, witnessed-change returns only | 16.90% | 87.29% | 88.77% |
| Above 256, first witnessed-change return only | 10.38% | 76.96% | 77.22% |

The three-yield estimate of 83.97% [83.37, 84.50] becomes 83.98% when every pending prior-life write is counted at respawn. Counting every step instead gives 71.88%. The distinction matters because some players revisit more often. At the end of 5,000 steps, the three-yield median eligible camera counts by player were 1,160.5, 915.5, 535.5 and 86.5. For the 10%-noise player, 90.93% of archived returns exceed 256. For the random player, none do. The prior 4.3-point effect at high load is insufficient to predict the result here.

The raw replays had 769 offset respawns out of 15,622 deaths under standard laws, 902 out of 15,829 with three yields. Treat respawn as a discontinuity and separate exact-anchor from displaced returns. No agent should receive the exact simulator transform as an implicit body sensor. The census can use coordinates for scoring.

## 5. What could teach the original write?

Let d be the distance from the first observation of the updated state to a later prediction. If a training chunk has L fresh rows and its phase is uniformly random, the chance that both rows land in one chunk is max(0, 1 − d/L). This is a calculation on timestamps, not a measured gradient. It deliberately omits extra terminal rows, prefixes, pending-write replay, the eye and any other teaching routes. It isolates the effect of a detached boundary on the link back to the original witness.

| Opportunity for credit on changed returns | Original DEV | Standard | Three yields |
|---|---:|---:|---:|
| First witness and any return share a 64-step chunk, averaging over returns | 11.30% | 1.88% | 1.74% |
| Same, 256 steps | 43.86% | 8.12% | 7.66% |
| First witness and **first return per event** share a 256-step chunk | 63.08% | 39.36% | 39.63% |
| Last clear sighting and a return share a 256-step chunk | 70.42% | 49.58% | 48.99% |
| First witnessed update ≥256 steps before return | 30.42% | 85.24% | 86.12% |
| First witness in a prior life | 0% | 84.12% | 86.72% |
| Last clear evidence in a prior life | 0% | 51.74% | 53.56% |
| Last clear evidence in a prior life on first return only | 0% | 44.10% | 46.64% |

This is the most consequential design finding alongside the visibility shortcut. The world can learn from nearby repeated evidence, and globally shared update parameters can generalize. A positive ordinary score cannot establish credit reaching the initial event. Equally, 7.66% would understate the opportunity on the first return alone. Test actual gradients at all three points. In the current [world](../../../saccade/model.py#L1089) the donor hidden state is detached before value projection, and [regression carry](../../../saccade/model.py#L943) is detached at chunk boundaries. Specify where gradients are desired before interpreting a null.

[Raw counts](counts.npz) · [Rates, intervals, matching and strata](results.json) · [Census implementation](census.py) · [Independent checks](verify.py)
