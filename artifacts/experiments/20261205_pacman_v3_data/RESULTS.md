# Verified v3 steering collection

## TRAIN store

The published `run/train_store/manifest.json` contains 1,000 junction roots from 639 native TRAIN episodes. Every root has five exact engine continuations and 48 byte-identical factual prefix observations. Their 16-observation continuations total 80,000 post-prefix observations, with 320,000 observations and 315,000 transitions overall. Policy counts are 411 human-like, 346 planner, and 243 walker roots. Starting levels span 1–11. The median exact turn-versus-straight separation at the pivot is 8.49 px. There are 791 strict perpendicular-displacement pivots. The other accepted roots have exact perpendicular heading and different physical direction at the pivot, with a blended displacement across the 6-update sampling interval.

The early schedule differs from the timed turn by at least 4 px within the suffix at 803 roots. The late schedule differs at all 1,000. Release and continued straight motion stay within 4 px of each other throughout these suffixes. Those arms supply an equivalence control in this collection. The recorded controls match archived scores, lives, levels, phase and readable player positions, and anchors pass an exact playfield hash. Every captured suffix frame decompresses to the expected native size.

At a 5:3 repeat of native to branch episode lists, the branch episodes contribute 15.28% of processed observations. The post-prefix branch observations contribute 3.82%. Giving one copy of each list would contribute 23.12% from branch episodes. These are frame counts under whole-episode replay. Duplicate factual prefixes are accounted for in this calculation. A separate fraction for supervised suffixes should be logged if the trainer masks their prefixes.

## Sealed DEV panel

The final panel contains 96 exact right-angle cases from distinct, held-out DEV episodes. It excludes the earlier junction-probe episodes and all TRAIN roots. Median first-observation turn-versus-straight separation is 7.81 px. Directional scoring verifies the exact engine on 96 of 96 pairs. Copying the previous position passes the first-frame 8 px bar on all 96, and the paired directional bar on zero. This makes direction and displacement the primary first-observation readings. Later frame endpoints can still measure drift.

The DEV panel SHA-256 is `4896352eb0c92da60bee4eeac9650e7c5eb1497454de565c1006f52c884e0ae1`. The source collector is pinned by its hash in the selection report. Original pinned game revision in the source manifest is `7407174c1d6a38be8cd230577489e39e0873145b`.

## Loader and integrity

All 32 shards passed their SHA-256 checks. All 5,000 branch episodes have the expected action alignment, unique branch IDs, original TRAIN lineage, and identical compressed prefix bytes within each root. A mixed batch drawn through the actual native stream loader produced the normal `[4, 72, 288, 288, 3]` shape. Separate scorer controls reconcile exact turn and straight trajectories, copy-position misses, and actual engine speed. The bulk and reserve capture jobs have exited.

[Training manifest](run/train_store/manifest.json) · [Sealed DEV panel](run/sealed_dev_panel.json) · [Exact collection counts](run/verified.json) · [Integrity and mixed-loader checks](run/integrity.json) · [Trainer and evaluator interface](HANDOFF.md).
