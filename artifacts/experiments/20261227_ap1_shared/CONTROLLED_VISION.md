# Which past did the world learn to use?

After checkpoint two: the new world is losing less on zero rewards and more when an event occurs. Cross-fitted calibration closes only a small part of that gap. Our existing forecast diagnostic fixes the **same uniform look tape** for every world. The new world had already learned with the 80% mixture for half its updates and the two older worlds had not. A matched uniform tape is necessary for studying memory reads in isolation. It can be an incomplete test of performance in use.

## Test

For the 5.12M and 25.6M checkpoints, compare the earlier AP1.5 recipe and this new parent on the same persistent DEV episodes. Start each game at reset, including ordinary respawns and per-world history. No percept or action closes into an environment. The physical trajectory, executed actions, rewards and endings are the same. The **fixations** are active. A deployed eye at its published inference rate chooses each look using the model's own earlier choices, current periphery and incoming forecast. If it did not publish, the legitimate uniform fallback stays in place. Use one paired random tape and keep fixed noise. Confirm that the reference uniform tape reproduces the earlier selected windows and conditional log scores to numerical precision before interpreting any small effects.

For each of the two independent predictors, replay all three information streams.

- Common uniform positions
- Where AP1.5's eye chose to look in its own run
- Where the new parent's eye chose to look in its own run

Only the source agent chooses anew. On a cross, the receiver takes in the recorded locations and computes its own observations and beliefs. Never copy latents between models. No prediction uses a future command or an unrevealed crop. A chosen action can enter afterwards when predicting the next reward, just as during training.

## Primary contrast

Average late next-reward negative log likelihood on the 144 persistent DEV worlds. Compare self-to-self as the operational estimate. Compare predictors on each of the same tapes, and compare tapes with each predictor held fixed. Split the self-to-self difference into an average of the two paths through these combinations. Secondary effects are continuation conditional on reward and subgroups such as player damage, changes, unchanged frames, awake and asleep. Report paired world intervals, actual exposure and null controls. The samples are individual policy draws and the 5.12M analysis is exploratory. The 25.6M reading is the more important comparison. No motor trained, no action-selection or return claim.

Do the full run only once training has yielded the device. It comes before judging the motor in use. Calibrate a small version on CPU first, checking equal generated streams on the recorded crop, across a multi-life boundary and at the 64-observation memory refresh. A shorter set of complete worlds is permissible for cost, declared and deterministically selected before looking at a score.

## Secondary test for the visual gap

The 32 short monitor episodes still had larger **fine** error at 5.12M, although their ordinary peripheral error had caught up. A gaze policy changes both the history already available **and the patch being asked for**. These must be separated before interpreting a comparison under the active eyes.

On 48 evenly spaced persistent DEV games and twelve uniformly selected transitions per game, use all three recorded gaze trajectories above. Hold the history fixed while requesting each of the three candidate locations on the target frame. On the same target, also compare the three earlier histories. This is a 3 × 3 table per predictor. The world receives exactly the same visual noise for all choices of current target. Check equality of the simultaneous physical outputs. Score the complete weighted error, separate contributions from coarse, fine and lighting channels, and mean squared color error on the predicted crop using the model's own decoder and the same current lighting code. Real crop reconstruction is a readout reference. Average by game and distinguish the pure-noise measurement. No simulated outcomes. This is a diagnostic of what the visual monitor is asking, without adaptation.
