# AP1-P4 stopped at the 4,000-update save

The service was stopped at 16:22 Sydney time and reports inactive. The final durable checkpoint is ckpt_33.pt at global update 11,813 and 16,898,048 total observations. The complete SHA-256 is 0a957e4c8b6c691c9e80ed3415aa30dd64806bd59c3f4f5397938f19754a72d9. Its state, model, optimizer, eye, streams, records, cache, carry and random state match the separately serialized latest.pt exactly. The trace contains 21 later chunks and has no later weight save to match them.

The frozen run retained 20% learned gaze and head 501. At 4,000 the game-over monitor and DEV lower bounds were −0.05610 and −0.03679 nats, against −0.01005. The ordinary reward, changed reward, continue-play and common-history checks pass. The canonical joint-outcome teacher was installed after the stop and did not train this checkpoint.

## Control and dynamics

The full sealed 100-junction DEV panel uses identical engine roots, commands and two sampler draws for each world. All figures are exact first-direction checks from real history. Both-right requires the turn and straight commands to work on the same draw. The fully refitted player reaches a 93/100 factual floor against 90/100 for base V4. The initial lightweight fit independently gives 106 both-right draws with a factual floor of 84/100.

| Readout | V4 base | After 4,000 |
|---|---:|---:|
| Both commands correct | 53/200 | 107/200 |
| Turn direction correct | 102/200 | 139/200 |
| Straight direction correct | 117/200 | 148/200 |
| Held reversal direction correct | 14/66 | 28/66 |
| Release direction correct | 46/62 | 50/62 |

The paired junction gain with the full fit is +27.0 points, with a 95% root-bootstrap interval of +18.5 to +36.0. Matched lightweight counts at 500, 2,000 and 2,500 were 73, 80 and 104 of 200. At 2,000 all completed world training still acquired uniformly. This brackets the gain before learned gaze. The later increase is not isolated to learned gaze. It also includes 2,000 additional soft CAER updates. The monitor G1 is 0.00175044 at the stop, down from 0.00180473 on base V4. This monitor addresses the latent prediction objective.

On the older 24-root ghost guard, late named-ghost misses are 39.2% on base V4 and 38.4% at 4,000. The paired interval, −10.6 to +9.0 points, leaves sustained ghost recovery unestablished. The newer long replay shows substantially more ghost loss than short starts. Its captured paths can diverge from the recorded game.

## Lifecycle and rewards

The exact-phase first-frame panel reuses the same recorded 96-frame histories and paired seeds from the prior V4 audit. Its probe fits only factual TRAIN tokens at each checkpoint. Both models' factual phase readers see every true READY and game-over target.

| Event | V4 base | After 4,000 |
|---|---:|---:|
| Correct READY at the actual restart | 2/48 | 3/48 |
| READY eight frames early | 1/48 | 1/48 |
| Visible game over at the actual frame | 0/48 | 0/48 |
| Fruit appears at actual spawn | 2/48 | 2/48 |
| Frightened ghosts at onset | 31/48 | 29/48 |
| Frightened ghosts still drawn after clearing | 18/22 | 15/22 |

Fruit capture modal reward rises from 10/16 to 12/16 and the bell from 3/12 to 5/12 on the separate exact reward test. Key capture stays at 7/9. The visible appearance and reward tests answer different questions.

Metadata replay matches the saved stream cursor. The fine-tune saw 4,096,000 observations with 8,963 READY transitions, including 6,434 with an intact death onset, plus 4,388 terminal frames. These are repeated exposures, not independent games. This establishes that the fine-tune continued to see full lifecycle sequences at about the prior V4 per-frame rate.

[Full steering result](run/step4000/steering-full.json) · [Held commands](run/step4000/held-light.json) · [Ghost guard](run/step4000/ghosts-light.json) · [Phase and fruit](run/step4000/events-light.json) · [Exact reward panels](run/step4000/reward-events-light.json) · [Stream exposures](run/step4000/exposure.json)

## Canonical eye change

The teacher now gives equal weight to the normalized future visual target and normalized joint next-outcome target. The latter adds the log probabilities of observed reward and of continuation given that reward. The 50/50 balance and temperature are unchanged. The changed credit is recorded in new eye checkpoints so a new run cannot consume the old reward-only label buffer.

CPU validation on frozen Pac-Man and Craftax compares all 49 crops on four scenes for each world. For each of the 196 alternatives per world the outcome score equals independently recorded reward plus the conditional continuation likelihood exactly, and the visual score is bit-identical after neutralizing continuation. The original renderer check passes when Chromium runs on the host. The training run remains stopped.

[Canonical teacher](../../../saccade/gaze_credit.py) · [Real-checkpoint parity](run/step4000/canonical-eye.json)


## Full display and matched rollouts

We fitted complete display bundles independently for base V4 and the stopped model. The stopped bundle reproduces 98.89% of factual screen pixels within 24 intensity units, detects visible Pac-Man in 96.9% of factual frames, and reads phase correctly in 88.8%. Those are 2,400 factual frames, not generated ones.

All seven matched replays used the same warm prefixes, recorded keys and sampler seeds. The long open-play start covers 150 dreamed frames and the six shorter starts cover 16 each. None ended before the requested horizon.

| Matched rollouts | V4 base uniform | 4,000 uniform | 4,000 with 20% eye |
|---|---:|---:|---:|
| Pac-Man missing, out of 196 visible opportunities | 136 | 101 | 101 |
| Pac-Man within 8 px, out of 196 | 11 | 45 | 44 |
| Ghosts missing, out of 306 visible opportunities | 260 | 189 | 207 |
| Wrong non-play phase, out of 213 real active frames | 37 | 31 | 34 |
| Ghost appearance or disappearance switches | 52 | 106 | 96 |

These scores compare each dream with the recorded trajectory and therefore include divergence. The shorter starts account for most of the Pac-Man control gain. On the long replay, he is still missing on 84/117 visible opportunities at 4,000 in both gaze modes. Greater ghost presence also exposes more flicker than the parent, which often drew none.

The event-aware pellet stabilizer is fitted and qualified against the actual final bundle. On independent factual frames it reduces ordinary pellet reappearances from 4,798 to 2,376 and raises correct removal-on-reveal from 139 to 231 out of 472. The solo clip uses this stabilizer and a display-only outline of the actual crop. The three-way comparison shows identical raw rendering rules for every arm.

[Full-reader scores](run/step4000/full-replay-scores.json) · [Matched comparison](run/step4000/matched-comparison.mp4) · [Solo clip](run/step4000/final-demo.mp4)

## CUDA display check

The real launcher rendered the fully refitted bundle and consumed all twelve scripted keys per gaze mode after warm-up. Median generation-to-display time is 121 ms for uniform gaze and 123 ms for the published eye. Median input-to-display time is 213 ms and 190 ms, respectively. The p95 input times are 251 ms and 244 ms. The SDL check exercises native CUDA generation and the renderer but does not measure monitor scanout. The warm frame medians imply roughly eight frames per second rather than the 10 Hz maximum configured in the launcher.

[Uniform timings](run/step4000/gpu-warm-uniform.json) · [Learned eye timings](run/step4000/gpu-warm-eye20.json)
