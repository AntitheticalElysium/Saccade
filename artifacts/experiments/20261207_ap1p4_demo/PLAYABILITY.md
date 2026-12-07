# Steering and display reliability

The stopped AP1-P4 checkpoint at update 11,813 is the only world in these tests. The input dispatcher, frozen sampler and renderer are separate. The renderer receives copies of latents and rewards. Nothing it reads, repairs or animates is returned to Saccade.

## Steering

The sealed 100 junctions use the same real prefixes with paired turn and straight branches and two native sampler draws. The reversal and release guards use the same exact simulator branches and shot seeds as the prior checkpoint audit. The baseline reproduces all four original direction counts. Guidance extrapolates the periphery prediction from the checkpoint's CAER-trained null-action branch to the directional branch at each physical sampling step. It leaves lighting, the fine crop, the carried context and the model's weights alone. The interactive version uses the original sampler on release.

| Direction test | Native | 1.5× first two physical passes | 1.5× all | 2× all |
|---|---:|---:|---:|---:|
| Junction turn | 139/200 | 159/200 | 158/200 | 169/200 |
| Junction straight | 148/200 | 162/200 | 175/200 | 180/200 |
| Both right on the same draw | 107/200 | 132/200 | 143/200 | 159/200 |
| Reversal | 28/66 | 36/66 | 39/66 | 51/66 |

The 2× both-right gain is +26 points with a paired root-bootstrap 95% interval of +18.5 to +33.5. Direction frequency is uneven. Turning down falls from 34/46 to 30/46 at 2× while turning up rises from 73/104 to 96/104. This is why the demo does not assign an apparent correct turn in the display.

The seven 96-frame CUDA replays include the live opening, three other opening states and three mid-game starts. The source history, seed and input tape match within each start. Independent CUDA baseline launches vary at this horizon. Their Pac-Man misses were 60 and 105, and Pac-Man position agreement within eight pixels was 227 and 220. The comparison with the recorded path reflects both changes in play and rendering discrepancies.

Applying 1.5× direction guidance continuously increases Pac-Man misses from 60 to 90, drops position agreement from 227 to 145, and increases named ghosts in reference-absent active slots from 136 to 336. A two-frame 2× boost after a new direction drops position agreement from 220 to 175 against its own repeated baseline. Limiting 2× guidance to the two predictions' player neighborhoods preserves the first-frame improvement, at 155/200 both-right and 51/66 reversals. It reaches only 148 within-eight-pixel observations in the long replay, with 91 false non-play markings against 37 or 55 in the baselines. The neighborhood uses soft presence scores from the display tracker. It only scales the conditional-minus-null correction and never supplies an actor coordinate to the engine. The focused sampler is available with **C** and starts off. Release always takes the original sampler. Median inference time across start medians is 157 ms with the focused assist and 112–115 ms in the baseline.

## Actor readout

A supplemental probe takes the denoiser's spatial state immediately before its linear projection to the 16 periphery channels. A matched probe sees those 16 channels. Both use the same frozen coarse sampling calls and exact first-step actor labels from 160 TRAIN scenes. They are calibrated on 80 TRAIN scenes from disjoint episodes and assessed on 90 DEV scenes. The scenes cover active play, disruption, READY, resumption and standby. A fallback only replaces a missing baseline actor and uses a threshold that adds no false sightings on the calibration scenes.

| Correct position within eight pixels on DEV one-step scenes | Existing viewer | Periphery fallback | Preprojection fallback |
|---|---:|---:|---:|
| Pac-Man | 53/79 | 53/79 | 71/79 |
| Named ghosts | 230/327 | 286/327 | 302/327 |
| False sightings over all actors | 10 | 28 | 22 |

The extra information exists in the physical representation on this panel. The same thresholds produce more false sightings on the first-step DEV set. On the seven 96-frame traces with an identical sample tape for every readout, the preprojection fallback plus the one-frame bridge changes Pac-Man misses from 106 to 82 and named-ghost misses from 416 to 207. The longest reference-matched Pac-Man gap is 27 → 17 frames, and the longest ghost gap is 71 → 17 frames. Correctly located ghost observations rise from 873 to 899. Ghosts shown in reference-absent slots rise from 236 to 283. Those long comparisons include real and imagined paths diverging. Reading the state costs no new denoiser call.

A separate pooled phase probe on the same one-step examples reads 35/36 READY or standby frames from preprojection, against 18/36 from the existing read. It reads 9/18 disruption frames against 5/18 and 32/36 active frames against 33/36. This is a small factual-prefix probe without transition or terminal coverage on long rollouts. It is left out of the viewer.

The simple display bridge preserves the last observed position for one missing active frame after two consecutive nearby detections. It discards the track on a phase change or a frightened-ghost reading. Coordinates from the bridge cannot renew a track. On 16 previously captured 40-step trajectories the bridge reduces Pac-Man drops from 63 to 48 and named-ghost visibility switches against continuously present reference ghosts from 170 to 135 in an active-phase-only comparison. Pac-Man gains six correctly located frames. On 30 separate factual lifecycle windows the same bridge adds two false Pac-Man sightings and five false ghost sightings. It offers no recovery for a sustained loss of model evidence.

## Gaze and pacing

The 6 Hz cap applies when there is no new key. A new direction can use an idle slot after 100 ms. The event pump continues while the worker generates, and the strip distinguishes a queued direction from one already sent. The outline eases from the old actual fixation to the new actual fixation over 80 ms. The easing never changes the selected crop. Playback rates of 5, 6, 8 and 10 Hz are available with the bracket keys.

The published 20% mixture selects 134 learned looks in 672 sampled frames across the seven replays. It changes Pac-Man/ghost misses from 60/365 to 59/351 and ghost visibility switches from 151 to 143. False non-play markings rise from 37 to 72 on reference-active frames. This is a small actor change and a materially worse phase reading. The E key permits live comparison with uniform acquisition while retaining the same world. The published head predates the joint-outcome objective.

[Sealed steering replay](run/reliability/control-v2.json) · [Focused steering replay](run/reliability/control-focused.json) · [Burst and repeated baseline](run/reliability/long-burst-stable.json) · [Focused long replay](run/reliability/long-focused.json) · [Actor probe](run/reliability/hidden-evidence.json) · [Same-rollout actor readers](run/reliability/hidden-long.json) · [Bridge guards](run/reliability/bridge-probe.json) · [Gaze comparison](run/reliability/playability-eye20.mp4)
