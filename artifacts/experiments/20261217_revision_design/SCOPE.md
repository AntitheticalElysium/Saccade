# Before Phase 2 · descriptive checks

2026-12-17 · base 2712ed67. Research and discussion only. No Phase 2 implementation, new training run, change to the corpus or canonical model. These are design checks on existing data and a replay of already collected actions. All uses of simulator states, occupancy and physical location are confined to measurement.

Questions to resolve before choosing the experiment:

1. Audit the claim that newest wins. Distinguish the last **clear** sighting, last geometrically visible sighting and latest eligible pose. How much harm to unchanged returns can a gain on changed ones afford? Stable controls in Phase 1 were selected in the same frames as changed targets. Keep that limitation visible. Report transport scenarios rather than population effects.
2. Replay the corrected persistent-world censuses, 128 worlds per player, standard and three-yield variants. Check the actual pressure on a 256-wide store before and after death, using distinct poses written by t−5 at query time, archived returns as well as all steps, and real player time shares. Distinct addresses measure exposure to load, not prediction accuracy.
3. How often is a terrain change visible without direct player manipulation? Count plant ripening and structure destruction separately, changes first noticed on return separately from later returns to previously witnessed changes, and interruptions by other visible entities. Count successful and unsuccessful attempts with the same commands. Measure ordinary AP1 DEV and persistent worlds. Examine how many worlds and independent events contribute. Classic's exact direction and block codes belong to the evaluator alone. Check replay against saved traces before using it.
4. Trace how the present code writes and reads evidence. Compare a revisable estimate with resolving evidence only upon retrieval. Identify how to preserve encounter identity, delayed credit, causal boundaries and 3D generality. Report unknowns and stop for design discussion. The regional-yield distribution and the actual Phase 2 treatment require a separate plan.

All results are descriptive. Worlds are paired within player where environment seeds match. Summaries must distinguish pooled episode counts, exposure-weighted rates and player strata.
