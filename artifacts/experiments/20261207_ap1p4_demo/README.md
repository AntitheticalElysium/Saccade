# AP1-P4 playable demo

The launcher loads the checkpoint's native v4 dream session and readers fitted to that checkpoint. The proposal selector chooses a model-generated observation. The remake renderer draws the decoded state.

The sustained demo uses the 5,000-update world and its final qualified look-token head. The default starting point is the first playable frame of a recorded level-one game after its READY prefix. The launch below uses the 100% learned-look policy and starts paused.

```bash
mkdir -p /dev/shm/pacdemo5k
TMPDIR=/dev/shm/pacdemo5k .venv/bin/python -m artifacts.experiments.20261207_demo_rollout_stability.viewer \
  --proposal-mode constrained --lifecycle latent --qualified-eye --eye-share 1 \
  --checkpoint artifacts/experiments/20261207_ap1p4_joint_look/run/look_scheduled/ckpt_35.pt \
  --reader artifacts/experiments/20261207_display_bundle/run/jointlook5000/display_ghosts.pt \
  --hidden-reader artifacts/experiments/20261207_ap1p4_joint_look/run/demo_5000/hidden-reader.pt \
  --phase-reader artifacts/experiments/20261207_ap1p4_joint_look/run/demo_5000/phase-reader.pt \
  --response-reader artifacts/experiments/20261208_display_response/run/response.pt \
  --device cuda --track-actors --scale 2 --fps 6 --paused --gaze --identity-handoff
```

Set `--eye-share 0.8` to play with the qualified 80% mixture. At 100%, the eye samples every crop from its learned distribution. See the [matched playback](../20261207_ap1p4_joint_look/run/demo_5000/qualified-eye-comparison.mp4) and [actor measurements](../20261207_ap1p4_joint_look/run/demo_5000/paired_replay.json).

The [temporal reader](../20261208_display_response/RESULTS.md) checks movement and contact evidence over recent observations. Its event decision controls presentation only. Omitting `--response-reader` selects the earlier continuous tracker for comparisons.

The earlier 2,500-update CPU command is a research replay.

```bash
.venv/bin/python -m artifacts.experiments.20261207_ap1p4_demo.play \
  --checkpoint artifacts/experiments/20261207_ap1p4_finetune/run/regraded/ckpt_30.pt \
  --reader artifacts/experiments/20261207_ap1p4_demo/run/step2500/reader.pt
```

- Arrow keys or WASD steer. A quick tap is queued for the next generated frame. Holding a direction keeps sending it. Releasing the keys lets Pac-Man continue in his current direction when the world predicts momentum. Focus loss clears held and queued input. The status strip reports the direction sent to Saccade.
- **Space** pauses, **R** restarts, **G** toggles the actual crop and **Esc** exits. Restart preserves pause. The new starting frame is shown as soon as the world is ready. **[** and **]** switch between 5, 6, 8 and 10 steps per second.
- **Tab** toggles step mode. A tap on an arrow key or WASD queues one model transition, even while a frame is in flight. Each press advances one observation and its gaze, representing six game-engine updates in the training corpus. **Tab** again returns to live play.
- The temporal display can hold the last observed pose at reduced opacity for up to two observations while a reader still reports the actor. A ghost's disputed distant return onto Pac-Man stays hidden until the position resolves. Other supported returns fade in at the new observation, while continuous contact and gameplay phases use the original decisions.
- The demo outline glides between the canonical policy's actual crops. The research launcher retains the historical eye and steering ablations.
- If the reader's directory has a fitted `pellet-qualified.pt`, the launcher enables it automatically. The 2,500, 3,000 and 4,000 bundles have this file. `--raw-pellets` restores the original display for comparison.
- `--headless 32 --timing path.json --record path.mp4` runs the recorded keys and saves the shown frames. Interactive timing also reports the delay from consumed input events to presentation.
- `--device cuda` is available once the training GPU is free. The default cap is 6 world steps per second, with early dispatch for a newly pressed direction when the worker is idle. The timing report includes actual frame cadence and input-to-display latency.
- `--scale 1`, `--scale 2` and `--scale 3` request different window sizes. The image keeps its aspect ratio when resized. On a tiling desktop, float the game window to keep its requested size.
- `--stable-sampling` correlates the initial coarse diffusion noise across steps. Native sampling remains available by leaving this flag out. Explicit `--episode` and `--prefix` choose a recorded warm start for diagnostics. [Matched reliability tests](RELIABILITY.md)
- The checkpoint-matched hidden reader supplies missing actor detections and the tracker associates them across active frames. See [Jump attribution and tracking](TELEPORTS.md) and [Steering and display reliability](PLAYABILITY.md).

## Reader audit

The current reader treats each periphery as one observation. A temporal candidate learns a causal residual from the current periphery and the preceding three, supervising Pac-Man, named and frightened ghosts, phase and lives from real TRAIN frames. A parameter-matched current-frame control sees the same corrupted training examples and repeats only the current frame. The temporal model is also evaluated with the past replaced by copies of the current frame. Compare these with the raw refit on independent factual windows, artificially corrupted factual windows, genuine one-step predictions with real history and long self-fed tapes. Frozen self-fed tapes provide a display comparison. Once trajectories diverge, agreement with the recorded game is a descriptive score.

The temporal candidate is optional via `--reader-adapter`. Keep it disabled for a live demo until its actor and lifecycle results justify the change.

## Verified controls and timing

The isolated launcher runs one outstanding world step. Pygame keeps polling while the step or warm-up runs. It discards the outstanding reply on restart and immediately presents the new starting scene, including when paused. The gaze toggle only repaints the current scene. The tests also cover key priority, release and focus loss. At 2,500, the new launcher reproduced eight archived frames exactly for uniform playback and eight for the published 20% mixture, including rewards and gaze coordinates. The renderer is still the pinned remake renderer. All checks ran on CPU.

One headless renderer smoke generated 32 frames. A later 29-frame synthetic keyboard trial through the live loop on two CPU threads, while training ran on the GPU, measured 205 ms median world time and 218 ms median presentation time per step. Twelve scripted keys injected during an outstanding frame reached the display in 334 ms median and 468 ms at p95. Those waits include the rest of the already-running step. The CPU number describes this host and workload. The launcher's CUDA path has yet to be benchmarked with the training GPU free.

[Scripted keyboard timing](run/live-input-timing.json) · [Control tests](test_controls.py)

## Checkpoint 2,500 findings

The real-frame audit comprised 3,639 observations in 122 held-out DEV clips from 22 games. We fitted the residual readers on 10,699 factual TRAIN observations. Exact phase changes were kept as a separate guard. A second fit continued both heads on the same 200 genuine one-step TRAIN predictions and paired real frames. Its held-out test comprised 60 native one-step predictions from different DEV games, in five 12-case cohorts. Neither training phase used the seven long-replay starts as labels. Once a self-fed run diverges from the original game, sprite or phase errors against the original continuation describe that divergence and do not provide definitive labels for the imagined game.

| Reading | Raw | Four-frame reader | Four-frame reader after native fit |
|---|---:|---:|---:|
| Clean factual ghost misses, out of 9,362 | 78 | 43 | — |
| Clean factual false ghosts | 38 | 137 | — |
| Clean factual first phase changes right, out of 114 | 96 | 89 | — |
| One-step READY right, out of 12 | 5 | 5 | 5 |
| One-step resume right, out of 12 | 4 | 3 | 4 |
| Frozen uniform replay ghost misses | 127 | 102 | 93 |
| Frozen uniform replay ghosts within 8 px | 14 | 14 | 13 |
| Frozen uniform replay ghosts on reference-absent slots | 182 | 208 | 253 |
| Frozen uniform replay wrong non-play phase, out of 213 | 15 | 13 | 49 |

Scene and actor failures have different causes. The short context makes ghost presence steadier and improves some position readings under artificial corruption. It does not provide comparable position gains on the native dreams. The true READY example is readable on 12 of 12 matched factual inputs across both the raw and temporal heads. On the generated inputs both get 5 of 12. The native fit also leaves this at 5. It is plausible that other model latents carry additional information, including the generated fovea inside the actual crop. In the saved replay the crop contains only 8 of 91 ghost misses under uniform acquisition and 5 of 57 at 20%, when measured against the recorded reference positions. That coverage is descriptive once the model's path diverges.

[Factual and frozen scores](run/step2500-readers.json) · [Native adaptation](run/step2500-native.json) · [Identical dream with both readouts](run/eye20-step2500-causal-comparison.mp4)

### Ghost association

A separate test estimated frame-to-frame cell and absence probabilities from factual TRAIN labels, then calibrated how much to use that prior against current low-confidence ghost observations on the 200 native TRAIN samples. The bounded variant uses only four frames. Its thresholds admit at most the raw reader's number of false-visible ghost identities on the calibration set, per identity.

On the independent one-step DEV sample, bounded association moved named ghosts within 8 px from 174/221 to 181/221, with false sightings moving from 5 to 6. A calibrated frame-only control gets 175/221 with 7 false sightings. The positional gain did not transfer to long self-fed dreams. Under the published 20% mixture the bounded association moved ghost position agreement from 44/346 to 45/346, reference-absent sightings from 208 to 255 and visibility switches while the reference ghost stayed visible from 24 to 41. The unconstrained association cuts those switches to 3 but raises reference-absent sightings to 543. These findings favor keeping the checkpoint-matched frame reader as the default.

[Association and matched-false calibration](run/step2500-association.json)
