# Saccade world display qualification

## Model-independent drawing

The standalone viewer reads a committed `Frame` with immutable positions, coarse structure and resource fields, phase, lives and outcome. The original schematic has no game assets or level template. It draws markers at observation coordinates, retains a visual cue when actors overlap, presents uncertain states without filling them in, and applies each sampled score increment once. Focus loss releases held controls. The host can play a checkpoint or inspect the archived output. A checkpoint and its reader must match by SHA-256.

The full CPU suite passed 95 tests with 8 skipped. Seven tests exercise the optional display. Cases cover coordinate boundaries and invalid positions, deterministic drawing, key press/release and focus loss, duplicate ticks, negative rewards and missing score data.

## Factual readout

Display-head fit used 10,353 native v2 frames, with 2,640 frames from 18 distinct TRAIN episodes reserved for calibration. The sampled factual DEV panel contains 3,072 frames from 32 other episodes. Threats in normal mode improved when the display predicted a categorical position or absence for each identity plus a separate subcell offset. Both columns use the same 8-pixel tolerance on continuous factual positions. These are measurements of semantic extraction from real latents. The source is the archived image labeler.

| Threat | Heatmap precision / recall | Position reader precision / recall |
|---|---:|---:|
| Ember | 65.8% / 60.9% | 95.6% / 85.0% |
| Rose | 80.9% / 86.8% | 97.7% / 88.5% |
| Tide | 79.0% / 74.3% | 98.5% / 90.9% |
| Gold | 96.7% / 65.2% | 97.6% / 92.0% |

The first intensity target selected the wrong blue and made the structure field nearly blank. A refit of its existing output layer drops MAE from 0.261 to 0.061 against corrected coarse labels on 512 DEV frames. The independent resource field has MAE 0.024 over all cells under its own label. Phase is 97.8% correct on the 74.9% of sampled DEV frames where it is displayed. Lives are 99.9% exact. Coverage and location of vulnerable actors are separate. The multi-instance heatmap still makes errors within frames where that mode is active.

On the full 155,907-frame DEV archive, the independent vulnerable-presence check cuts false appearances in frames with no vulnerable threat from 24.9% to 0.36%. Presence recall changes from 98.7% to 97.8%. The additional player-presence classifier is rejected by error count. The retained player tracker places the player within 8 pixels on 97.4% of visible frames and incorrectly renders a player on 16.6% of frames where the factual label is absent. These are readout limitations before rollout error. Neither visual phase nor keyboard input is used to hide them.

## Native and persistent world smoke

The CUDA training job was left alone. A native v2 CPU replay applies real command tokens to the model. Fixed-command paths with and without drawing match bit for bit on generated periphery, outcomes, belief carry, record, cache and RNG state. Changing just the first command changes the first generated periphery. Mutating the published copy of the tokens leaves the world state intact. A separate 64-frame archive replay runs with no reward record and keeps the score unavailable. The CPU-only persistent-context smoke exercised a different, three-update checkpoint and maintained distinct raw and context record states through generation. This verifies the route and does not qualify the main persistent checkpoint or its steering.

The final bundle passed all 40 paired steps. On the CPU reference path, median / p95 is 166 / 174 ms for the world, 1.90 / 2.44 ms for reading state, and 1.44 / 1.83 ms for drawing. This timing is CPU-only and excludes presentation to a monitor. The live sequence started at a warm score of 340 and reached 630 from its sampled rewards. The GIF is a 10 Hz playback of those generated frames and demonstrates the renderer. Its replay speed is independent of the measured world-step speed.

[Launch and reader refit](README.md) · [Position metrics](run/refined.json) · [Structure metrics](run/terrain.json) · [Presence metrics](run/display.json) · [Paired trace and timing](run/verify.json).
