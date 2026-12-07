# Matched comparison after 500 learned-acquisition updates

The frozen checkpoints come from the same v4 fine-tune. The 500- and 2,000-update world checkpoints were trained with uniform acquisition. The trace from 2,000 through 2,500 records 500 updates at a 20% learned mixture, all using served head version 501.

Three comparisons distinguish snapshot quality from using the eye during playback:

- 500 versus 2,500 with uniform inference, the requested common-gaze comparison.
- 2,000 versus 2,500 with uniform inference, bracketing the 500 updates of learned acquisition.
- Uniform versus 20% learned inference on the same 2,500-update world. The latter uses version 501, the eye used during training. The arms share the uniform-window draw when the learned branch is inactive.

All seven previously scored DEV roots use the exact same real prefixes, recorded keys, sampler seeds and requested horizons. The original game renderer draws decoded imagined states and supplies no game logic or feedback to the model. The display uses the long test followed by the same two short starts (short indices 1 and 3). The numerical score includes all seven starts.

Every checkpoint has a separate lightweight CPU reader refit. A factual TRAIN-only affine adapter maps the new encoder to the reference token basis, and the player, ghost and phase/lives heads are then refit with the real pixel/state labels. The inherited detail readout uses the fitted adapter. Threshold calibration uses separate TRAIN games. A held-out factual check excludes the replay episodes. Each bundle records and checks the full checkpoint digest. All replay, calibration and rendering jobs use CPU only at low priority.

The 2,500-update gate attempted 40% learned acquisition and retained 20%. The monitor game-over lower bound was −0.039597 at that rung, against −0.010050. That test concerns widening the mixture. The videos compare the 20% policy used during training and the uniform control.

[Reader fit](readers.py) · [Replay](replay.py) · [Renderer](render.py) · [Qualification](../20261207_ap1p4_finetune/run/regraded/eye_qualification.jsonl).

## Matched playback

All four arms finished all 246 requested dream frames. The seven action tapes match exactly. Actor miss counts use real active frames where the relevant actor is visible. Ghost switches count all predicted changes in a ghost's visibility. The phase score counts frames labeled outside active play while the real game is active.

| Metric | 500, uniform | 2,000, uniform | 2,500, uniform | 2,500, eye at 20% |
|---|---:|---:|---:|---:|
| Pac-Man missing / 196 | 24 | 136 | 33 | 22 |
| Pac-Man within 8 px / 196 | 45 | 21 | 42 | 45 |
| Ghosts missing / 306 | 103 | 161 | 91 | 57 |
| Ghost visibility switches | 92 | 85 | 157 | 99 |
| Wrong non-play phase / 213 | 31 | 75 | 15 | 72 |

The uniform playback recovers much of the regression from 2,000. On the same 2,500-update world, the 20% learned mixture makes Pac-Man and ghosts more visible but has substantially more off-phase frames. The long replay accounts for all 57 additional off-phase frames. Its phase reader shows Standby on 69 frames, versus zero under uniform playback. The two arms reach comparable positions, so better sprite visibility alone does not establish better control. The observed benefit after the 500-update training interval cannot be isolated from the additional soft CAER updates without a matched uniform continuation.

On 32 sealed junctions with two matched draws, both keys produced the correct first direction in 21/64 at 500, 28/64 at 2,000 and 34/64 at 2,500 with uniform looks. The paired root bootstrap difference at 2,500 is +20.3 pp [4.7, 35.9] against 500 and +9.4 pp [−4.7, 25.0] against 2,000. Most of the gain is in the straight arm. The three factual first-direction floors are 27, 25 and 26 out of 32. This is a checkpoint comparison under a common gaze regime.

On the 476 held-out factual reader frames, correct phases were 88.9%, 88.9% and 89.3%. At 2,500, the reader puts Pac-Man within 8 px in 334/345 visible cases and ghosts in 1,037/1,056. The train trace's gaze-switch rate fell from 97.95% to 97.29% across the preceding and current 500-update intervals. Mean jumps fell from 3.61 to 3.51 cells. The comparison uses different training frames.

[Scores](run/summary.json) · [Sealed steering subset](run/steering.json) · [Three-way replay](run/step2500-side-by-side.mp4).
