# Display continuity on the 5k checkpoint

The revised display is active in the [qualified viewer](../20261207_ap1p4_demo/README.md) with the matched phase reader and identity handoff. The eye sampled every crop with candidate 1213. The frozen world, proposal selector, rewards, terminal decisions and keys were shared within each comparison. The display ran downstream on saved observations.

## Matched replays

We collected 4,173 generated steps in ten runs. The first six informed the design. Four fresh starts had 420 steps each. We used the four to check the final arbitration design, then checked a stricter absence rule against recorded frames. Counts in the table are on the four new runs. A step over 16 observation pixels counts as a jump when both positions were visible during consecutive active frames. The tunnel uses the existing wrapped distance. A return is a displacement over 16 pixels between active sightings separated by one to six intervening frames. It can include a phase interruption.

| Measure | Earlier | Updated |
|---|---:|---:|
| Player jumps | 9 | 0 |
| Named ghost jumps | 59 | 0 |
| Player returns after a short gap | 28 | 17 |
| Named ghost returns after a short gap | 135 | 51 |
| Player absent on common active frames | 65 / 753 | 41 / 753 |
| Ghost absent on common active, named-ghost opportunities | 293 / 2,288 | 235 / 2,288 |

Absence uses only the intersection of both displays' active frames and skips frightened intervals for named identities. That matters because the updated display spends more time in active play. The four new runs have 753 versus 919 active observations including their warm frames. The updated view showed more movement. Displacements between 1.5 and 16 pixels rose from 472 to 568 for the player and from 1,185 to 1,536 for named ghosts. These are measures of presentation. Self-fed trajectories can legitimately diverge from the recorded continuation.

## Why it happens

On the ten runs, 162 of the 163 original consecutive jumps coincided with raw phase changes or a frightened cue that bypassed the normal association path. A tentative phase label could reset a track while the presentation still showed active play. A frightened detection could bypass association for all four named identities. The older identity check could also choose a different location after the tracker had already updated its own anchor.

The rendered discontinuities are avoidable. Of those same 163 cases, both heads favored a position near the jump destination in 77, and 63 of those lacked even a weaker local alternative. The heads inspect two layers of the same world. Their agreement cannot establish a unique correct location in a generated observation.

For 387 of 811 remaining missing ghost readings after warm-up, both heads favored the same distant position, over 16 pixels from the last visible position. They disagreed or provided partial support in 392. Neither produced a confident detection in 32. A confident peak must beat the absence class and exceed 0.15, and agreeing peaks must be within eight pixels. The full [evidence counts](run/evidence.json) are per replay.

## Display changes and costs

The viewer checks for sustained, consistent motion from multiple actors before accepting a conflicting freeze cue. A final association stage remembers the positions actually presented, considers weak nearby evidence, eases moderate corrections, and briefly holds uncertain observations. Strong absence evidence ends a hold. Long gaps permit reacquisition, and confirmed restarts clear the anchors. This introduces some lag and can keep an actor visible after evidence weakens. The first strict rejection prototype suppressed jumps but increased player and ghost absences on the first two runs. We rejected it.

On the corresponding real frames, player misses decreased from 57 to 48 and ghost misses from 110 to 74. False player sightings rose from 125 to 137. False ghost sightings fell from 103 to 94. The number of displayed death starts more than two steps from every labeled onset fell from 87 to 41. Both displays detected only 3 of 12 true onsets within two steps. Real positions and phase labels are available for those controls. Position visibility is measured against the pixel reader and includes occlusion.

The actual viewer and isolated audit agreed on every phase and every active-frame visibility decision over the opening's 658 steps. Position rounding differed by less than one pixel. [Viewer check](run/viewer.json)

## Reproduction

From the repository root, run the modules below with the project Python. The capture uses CUDA. Analysis uses the CPU. The video shows selected before-and-after trajectories from the last four replays, with a pause on the earlier jump.

~~~sh
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.tapes
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.audit 0 1 2 3 4 5 6 7 8 9 --modes baseline supported --tag screen
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.audit 0 1 2 3 4 5 6 7 8 9 --modes baseline supported --tag truth --factual
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.evidence
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.verify_viewer
.venv/bin/python -m artifacts.experiments.20261208_actor_continuity.clip screen supported
~~~

[Numeric tracking clip](run/tracking.mp4) · [Generated observations](run/screen.json) · [Factual controls](run/truth.json)
