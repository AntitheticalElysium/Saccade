# Verified stop and action-data audit

The fixed-context service was stopped on request. The last training log is update 3,325 at 3,404,800 frames. The recoverable checkpoint is update 2,500 at 2,560,000 frames. Both `ckpt_02.pt` and `latest.pt` load with the optimizer, provenance and five carried record fields, and their entire archive contents passed CRC. The six checkpoint-pinned source files match their hashes and were copied to `source_at_stop/`. The GPU trainer exited and the scheduled midpoint evaluator never started.

## Which training data are missing

| Readout | Result |
|---|---:|
| Ordinary v2 TRAIN corpus | 1,063,151 transitions |
| Collector-verified TRAIN telemetry | 87 episodes and 49,035 active transitions with heading |
| Exact right-angle heading changes in that sample | 6,367, or 13.0% |
| Matching key was already held | 2,472 of those 6,367 turns |
| Matching key pressed on this step | 3,894 of those 6,367 turns |
| Exact alternatives in the old captured pilot | 114 paired roots |
| Strict first-frame right-angle versus straight contrast in that pilot | 0 of 114 |
| New sampled TRAIN roots with factual replay agreement | 61 of 64 |
| New exact first-frame turn versus straight pairs | 61 of the verified 61 on the commanded-axis test, 47 on the stricter angle test used for the old pilot |

The full-corpus visual proxy only recalls 18.8% of exact heading changes where its motion checks are eligible, so its apparent-turn counts should not be interpreted as scarcity of factual turning events. The natural logs include many turns, almost always in the direction of the player's eventual key. The missing intervention is the same history followed by both a turn and straight continuation at a point where the key determines which actually happens. The old fork collector selected mainly for separation after 30 game updates. Even with at least 4 px of first-step positional separation on 101 of its 114 pairs, none teaches that strict perpendicular-versus-straight distinction. It also spends 47 of each 57 transitions on matched history and ten on the suffix.

In a separate early-key replay, 30 of 32 factual branches matched the archive within the same positional tolerance. An early held key diverges by at least 4 px on observation two in 21 of 30 and on observation three in the other nine. None diverges on observation one. Delaying the on-time key by one observation changes the factual pivot step in 30 of 30. This supplies directly measurable timing contrasts alongside immediate turns. The replay scripts generated telemetry only.

## Size of the steering signal

Across the 101 existing TRAIN pairs with first-step position separation of at least 4 px, the engine's median separation is 10 px. Median visibly changed RGB area is 0.33% of the viewport, and two of 81 periphery cells account for at least 90% of median branch-difference energy. The median share of latent difference in the neighborhoods of the two player positions is 99.95%. This measures the ground-truth contrast under the frozen v2 sensor. The older per-frame model residual on factual turns was already concentrated in the player cells. These readings call for a steering-specific behavior gate and better sampling before assuming a new pixel weighting or lower resolution will help.

## Bundle to test

Keep the six-update cadence and the ordinary corpus. Add verified TRAIN-only branches for turning, continuing, releasing, and early or late input. Select using first-turn and timing labels from exact engine replay, and sample their scored continuations deliberately. Report the actual supervised suffix dose after context. The 114 previous alternates contribute only 1,140 new post-anchor transitions. Regular concatenation into the million-transition corpus would make such a store sparse. The recommended first production tranche is hundreds of diverse roots, with an explicit branch-target mix and a real trainer throughput check before committing the final schedule. Build a separate exact same-start right-angle panel because the existing held-key panel primarily measures reversals.

The strongest architecture change to bundle with targeted data is the one-pass shared random-noise history, separate from Mamba's raw record. That mechanism is verified on CPU, while this audit establishes collection yield. The combined training outcome and GPU throughput remain open. Generalize steering only after measuring first-turn direction and movement speed, later engine-relative drift, and ordinary event behavior. Retain the native matched checkpoints for reference.

[Stop record](stop.json) · [Factual census](census.json) · [Targeted branch yield](turn_tape_summary.json) · [Timing replay](timing_tape_summary.json) · [Frozen sensor differences](differences.json) · [One-pass context proof](../20261205_random_context_audit/RESULTS.md).
