# Sustained Saccade play

This experiment uses the stopped AP1-P4 checkpoint at update 11,813 and the tracked actor display. The same human command and Saccade history go into every coarse proposal. A score estimates continuity of visible actors and how consistent a candidate's movement is with recorded transitions under that command. Saccade finishes and commits one proposal. Its native fine crop, record, temporal cache, belief, reward and termination are still in the loop. The display never supplies a new position, death, pellet or reward.

The search batches only the physical denoising passes. Each frame uses one fine pass and one commit. Lane zero keeps the native random draw order, including for rewards and termination. The other proposals have a separate generator. [ScalingNoise](https://arxiv.org/abs/2503.16400) inspired selecting the initial noise through trial samples. Its long-video experiments do not establish action adherence in this setting. We measure that separately on exact engine branches.

## Design comparisons

- The actor-only selector favors nearby well-supported actors, with no term for the requested direction.
- The motion-aware selector also scores the proposed direction under a model fitted to 47,366 real transitions. Its factual direction accuracy is 97.7% over 101,203 held-out transitions, compared with 82.1% for repeating the prior heading.
- The cautious selector overrides the native proposal only for a larger score improvement. It failed the first held-out long replay, with a 213-frame Pac-Man gap.
- The lifecycle-aware selector scored the predicted phase against a duration-aware transition model trained on recordings. It did not improve the three long replays over motion-aware selection.
- The mixed bank adds one guided alternative instead of applying steering guidance to the whole world. Its first-frame steering merits are assessed separately from sustained play. One of its long replays still had a 104-frame ghost gap.
- The expanded bank keeps the projected and preprojection position hypotheses separate for every actor and considers eight alternatives.
- The player-priority bank uses the eight alternatives but filters out choices with lower player support before comparing the ghost evidence.
- The richer standalone phase reader improved the small exact READY panel, but it labeled active frames as non-play more often on the long replays. It did not enter the viewer.

## Verification

The pilot uses three established 96-frame cases. The long panel uses three other openings and 384 recorded commands each. The stress replay runs up to 720 steps with paired histories and inputs. After game over, the run ends and the shortened length is reported. Long-distance agreement with recorded coordinates includes legitimate differences in imagined behavior. The sealed steering panel separately tests a requested turn and a straight command against exact first translations of the game engine.

### Measured sustained play

| Same 720 requested steps from one held-out opening | Single sample | Four proposals | Eight with both readers | Eight with player priority |
|---|---:|---:|---:|---:|
| Steps completed | 495 | 720 | 720 | 720 |
| Consecutive active Pac-Man jumps over 16 px | 0 | 0 | 0 | 0 |
| Longest Pac-Man disappearance during reference play | 97 | 22 | 48 | 17 |
| Longest ghost disappearance during reference play | 82 | 77 | 56 | 49 |
| Moving steps | 58 | 227 | 205 | 252 |

The baseline stopped at step 495. Moving-step counts use each run's full observed duration. At the common first 384 steps, the four-proposal version moves on 176 steps compared with 58, and shows Pac-Man on 248 reference-active frames compared with 113. Its two other 384-frame tests are mixed. It ends one run at step 345, although the baseline reaches 384. Longest Pac-Man gaps across the three tests are 22, 24 and 14 versus 97, 22 and 52 in the baseline. The full two-minute clips still visibly lose ghosts and sometimes produce non-play phases.

The player-priority bank completed all three 384-frame replays, with longest Pac-Man gaps of 24, 17 and 38 and longest ghost gaps of 25, 18 and 44. It was selected for the demo because it also finished the two-minute run and reduced long ghost gaps. In that stress replay it displayed Pac-Man less often than the four-proposal bank, even though its longest continuous gap was shorter. The primary footage is the full player-priority replay.

The one-step steering panel uses 50 sealed junctions and two draws. Both requested directions work on 60/100 paired draws with one sample, 66/100 with four, 70/100 with eight, and 71/100 with player priority. Correct samples for both directions exist in 76/100 four-proposal draws and 84/100 eight-proposal draws. The gap between available and selected proposals leaves room to improve the scorer. The absence of a correct proposal on some starts limits what ranking alone can achieve.

Late-history diagnosis supplies the same checkpoint with the preceding 48 factual observations at late indices where the self-fed rollout hid Pac-Man or marked the screen as non-play. Across 36 such slices from the four-proposal test and two new draws, Pac-Man is visible in 60/72 predictions and localized within eight pixels in 55/72. Changing the history and sampling again tests a condition on the checkpoint. It provides evidence for rollout drift and does not assign every error to a particular memory component. The literature trains against self-generated history in the first place. [Self Forcing](https://arxiv.org/abs/2506.08009)

The sampled periphery, preprojection representation, gaze, actions and rewards matched bit for bit when the split sampler used a single proposal for 16 actual checkpoint frames on the CPU. The 18 sampler and viewer tests also passed.

The actual keyboard-loop smoke delivered all 12 scripted direction changes with the player-priority bank. The median input-to-display time was 205 ms, and the median interval between presented world frames was 165 ms. Those timings end at SDL presentation and exclude monitor scanout.

The viewer accepts the tracked demo's keyboard and display settings and a proposal mode. For example, from the repo root:

~~~bash
.venv/bin/python -m artifacts.experiments.20261207_demo_rollout_stability.viewer \
  --proposal-mode constrained \
  --checkpoint artifacts/experiments/20261207_ap1p4_finetune/run/regraded/ckpt_33.pt \
  --reader artifacts/experiments/20261207_display_bundle/run/ft4000/display_ghosts.pt \
  --hidden-reader artifacts/experiments/20261207_ap1p4_demo/run/reliability/hidden-reader-480.pt \
  --track-actors --device cuda --scale 2 --fps 6 --paused --gaze \
  --episode 46 --prefix 42 --seed 5359631
~~~

The demo serves the checkpoint's published canonical eye policy automatically, including its qualified mixture. The uniform and deliberate policies used in the historical comparison clips are research arms. There is no eye-mode switch in this launcher.

[Matched 64-second replay](run/long_qualification-constrained-episode_46.mp4) · [Full player-priority replay](run/long_actor_priority-constrained-episode_46-full.mp4) · [Long panel](run/long-baseline-steer-guarded.json) · [Player-priority validation](run/long_qualification-constrained.json) · [Stress results](run/long_stress-baseline-steer-expanded.json) · [Player-priority stress test](run/long_actor_priority-constrained.json) · [Sealed steering](run/keys-baseline-steer-expanded.json) · [Player-priority steering](run/keys-constrained.json) · [Late factual-history test](run/history-recovery.json) · [Keyboard timings](run/live-actor-priority.json)
