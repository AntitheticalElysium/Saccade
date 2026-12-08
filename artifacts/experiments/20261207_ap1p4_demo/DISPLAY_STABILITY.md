# Display-only pellet stabilization

The current readout had a visible consistency problem even when given real frames. The first temporal fit reduced reappearances but retained obsolete dots after consumption. The qualified fix fits a small causal classifier from the committed coarse token at the pellet's cell and the original detail logits. Training gives new removals dedicated samples and includes still-present but temporarily covered dots. Only past and current latents enter the display. Future clear observations are used solely to construct TRAIN labels. No reward-driven removal rule or permanent deletion latch is introduced.

Training, calibration and DEV use disjoint episodes. Each checkpoint has 66 fitting clips and 23 TRAIN calibration clips after incomplete clips are dropped. The binding includes the model and original reader digests. Thresholds are set on TRAIN calibration. The independent DEV test uses 28 clips and 472 removals established from clear observations. Named figures are ordinary dots. Power pellets continue on the original display path.

| Checkpoint | Real DEV pellet reappearances | Newly revealed removals shown promptly | Total errors on known pellet sites |
|---|---:|---:|---:|
| 2,500 | 4,644 → 2,357 | 122 → 204 / 472 | 18,286 → 11,922 |
| 3,000 | 4,675 → 2,441 | 123 → 222 / 472 | 18,298 → 11,492 |

On the original seven frozen tapes with 20% eyes, pellet reappearances fall from 690 to 428 at 2,500 and from 587 to 313 at 3,000. The paired presentation uses the same latents, commands, seed and world outputs. On all 246 presentation frames at each checkpoint the non-pellet render state and the power-pellet bits match exactly. Added CPU work is about 1.0–1.1 ms per frame before rendering. Presentation history clears on restart and when the native display advances the board.

The named-ghost diagnosis is separate. On the 3,000 checkpoint's fixed first-frame tests, the ghost reader reports absence on all 47 missed named ghosts. Merely lowering the confidence thresholds recovers zero. Forcing it to return its best on-screen position would locate only 4 of those 47 within 8 px. Ghost rendering retains the current reader.

[2,500 scores](run/step2500/pellet-stability.json) · [3,000 scores](run/step3000/pellet-stability.json) · [Timing and parity](run/pellet-integration.json) · [Same frozen tape before and after](run/step3000/pellet-side-by-side.mp4)
