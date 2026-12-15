# Event support for the Pac-Man demo

AP1-P4 remained on its GPU job. This audit uses the committed data plan, earlier Direct/Flow results and a frozen v2 CPU screen in this folder. It does not alter the overnight experiment, model code, or display.

## How sparse is the actual learning opportunity?

The exact native seed-1 schedule produces 12,802,048 observations. We reproduced the trainer's first eight update cursors against `Streams.next` and the total exposures against the v4 coverage audit. The 64-step stage uses 16 streams, so a short update contains 1,024 observations. All events below refer to exact transitions, including visible history where specified.

| Transition | Physical events in v4 | Emitted across training | Mean per short update | Short updates with zero |
|---|---:|---:|---:|---:|
| Successful keyed open-junction turn | 79,932 | 511,426 | 40.92 | 0.0% |
| Death | 6,518 | 41,756 | 3.34 | 2.9% |
| Death-to-READY | 4,380 | 28,050 | 2.25 | 9.1% |
| READY with the death onset retained | 3,141 | 20,123 | 1.61 | 18.4% |
| Game over | 2,138 | 13,683 | 1.09 | 31.9% |
| Fright start | 8,166 | 52,218 | 4.17 | 0.9% |
| Fright end | 8,695 | 55,599 | 4.45 | 0.6% |

Game over is one frame in roughly 936. READY is one frame in roughly 456. These transitions also change a small part of the image. Multiplying V4 frame prevalence by the affected-token fraction measured on the frozen V2 paired bank gives illustrative periphery token opportunity fractions of 0.0040% for terminal, 0.0216% for READY, and 0.1027% for open-junction turns. The estimate is a support proxy, not a measured V4 loss or gradient allocation. Relative to v2, v4 adds complete restarts as independent histories (2,312→3,141), yet its emitted complete histories fall (27,813→20,123). That specific coverage difference can matter even with thousands of examples.

[Exact exposure audit](run/exposure.json) · [Previous timing and forecast interventions](../20261206_pacman_failure_localization/RESULTS.md).

## What the earlier Direct/Flow work actually established

The early failure was primarily in the continuation head on that run. On simulator forks the true policy death rate was 13.1–14.4%, while predicted death was 0.046–0.070% even with true encoded successors. S72–S76 added terminal-tail supervision using the actual arm-specific paths. The support loss pairs final alive/dead on both factual and generated-prefix representations. It is a separate likelihood for the outcome head. At its ordinary zero dynamics-support mass, it did not give the video/latent generator extra terminal reconstruction loss.

The later S83 test let that temporal label gradient shape Direct's generated latent. On the matching two-step recursive archive path it raised recovered fatal-safe movement from 31.5% to 44.5% of truth. Transfer was much weaker. On the corrected 104 policy forks the difference in their normalized movement units was +0.0107 [−0.0006,+0.0216], below the predeclared materiality requirement. The 965-root branched check gives +0.0095 [0.0055,0.0131], inside its ±0.0152 equivalence band. Increasing terminal diversity from 300 to 7,501 at fixed tail draws also failed to produce a material generative rescue in the old Direct/Flow experiments. The conclusion pertains to those recipes and distributions, rather than all ways of collecting data.

The present Pac-Man head behaves differently with true input. On 24 exact game-over states it already predicts termination at 99.8% given the factual percept and 14.4% given the sampled percept under the same preceding history. Transplanting the early Direct/Flow head fix would address a bottleneck that is already cleared on this panel. A matching analogy is the later generator supervision, tested on the same path the demo will run.

The earlier Craftax E14 positives-only weighting test is a warning about class balance. It caught more real changes yet hallucinated 24–30% of failed attempts. Giving the same dose to the potential effect region on success and failure cut that rate to 2–3%, while reducing recall. E21's auxiliary event readout also improved some predictive features without reliably rendering the event. A demo loss needs actual successor targets at the event and at nearby held states, plus a final generated-state guard.

[Direct/Flow decisions](../../../d4mj/spec/DECISIONS.md) · [Paired terminal implementation](../../../d4mj/agent.py#L145) · [Recursive terminal evaluation](../../generated_latent_outcome_recursive/report.json) · [Expanded recursive fork evaluation](../../generated_latent_outcome_recursive_branched/report.json) · [Historical E14 and E21 notebook](../NOTEBOOK.md).

## Initial event supervision screen on frozen v2

Use an identical bank of 24 TRAIN READY histories and 24 TRAIN terminal histories, each with the true boundary and an earlier still-dying negative, plus 24 ordinary frames. Fit only the already-existing periphery output matrix. Training targets are the real observed tokens, with input features taken from the four native sampler calls. In evaluation each fitted matrix participates in all four calls, so the readout can measure its own downstream sampling effects. The native physical implementation matches the original sampler bitwise on the shared smoke slice. The late visualization scorer is the same frozen factual-token reader in each arm; this measures the generated visible phase and is not a test of the demo's terminal controller.

| Mode | READY exactly / early | Game over exactly / early | Steering pair both right |
|---|---:|---:|---:|
| Native v2 | 9 / 2 | 2 / 2 | 8 |
| Event-dense full-frame loss | 12 / 2 | 8 / 5 | 9 |
| Focus on the positive only | 24 / 20 | 11 / 14 | 7 |
| Same focus on positives and early negatives | 15 / 6 | 13 / 11 | 3 |
| Factual decoder check | 24 / 0 | 24 / 0 | — |

Each displayed count has denominator 24. The dense-window refit produces a better point reading for both events than the native output, at a smaller early-call and steering cost than either site-weighted fit. Relative to the full-frame refit, sharpening the event alone increases early calls disproportionately. Matched region weights partially reduce that bias but harm steering in this test. This reproduces the practical trade-off behind the earlier label-focused experiments at the level of complete sampled frames. Because every refit uses the event-dense bank and the native checkpoint has a long earlier training history, the whole-window result is not a matched from-scratch data ablation. It shows event-specific experience and a little supervised optimization can move the visible forecasts through the existing architecture.

[Held-out replay details](run/refit.json) · [Episode-paired differences](run/refit_paired.json).

## Follow-up with closer negatives and preservation

Use 16 training roots per event, fit with both immediately-before and earlier negatives, and add an explicit anchor for the frozen world's outputs on ordinary-play histories under two commands. The full-window and event-region refits use the same anchor and differ only by the event-region weights. Evaluation uses separate V2 FINAL episodes. Its factual phase reader detects all 16 actual boundary frames and has zero early calls for either event or lead.

| Mode | READY on time / one step early / eight steps early | Game over on time / one step early / four steps early | Steering both right, out of 24 |
|---|---:|---:|---:|
| Native | 6 / 5 / 2 | 6 / 5 / 2 | 8 |
| Guarded full-window | 6 / 5 / 2 | 6 / 5 / 3 | 8 |
| Guarded event region | 3 / 4 / 2 | 7 / 6 / 6 | 7 |

Each event entry has denominator 16. The guard test shows why it would be premature to use these remapped outputs in a live demo. The less intrusive arm preserves the tested steering response but does not improve boundary predictions. The focused arm still makes a timing trade-off, despite close negatives and explicit ordinary-output matching. These finite screens use the existing output layer with the rest of v2 frozen. They do not exclude a repair that adapts the denoiser and its use of history, or a benefit from the new v4 data and record after full training. Neither screen tests the continuation head under its own rollout outputs.

For a short demo-specific pilot, the strongest candidate is ordinary generative training with a controlled mixture of intact restart and game-over trajectories, containing the lead-in, actual transition and settled outcomes. Keep the ordinary replay and the near-boundary negatives in the same training mix. Decode native generated futures at both sides of the boundary and check the actual continuation signal and paired steering on unused episodes. A focused positive-only loss has clear adverse evidence here. The completed checkpoint must decide whether this separate repair is needed.

[Held FINAL follow-up](run/guarded.json).

## Dreamer 4 and robotics

Dreamer 4 uses a broad x-space shortcut-forcing MSE for Minecraft dynamics and a signal ramp, with no demo-style event mask reported in that objective. It uses event annotations for downstream task prompts and sparse rewards. The agent-stage data has uniform and task-relevant roles, and dynamics continues on the uniform sequences. Its published Minecraft data contains 2,541 hours at 20 Hz, about 183M raw frames, with a 90/10 split. This is about 165M raw TRAIN frames versus 2M physical training observations in Pac-Man v4, before counting repeats in either optimizer. The paper also changes token capacity (256 spatial tokens in the Minecraft setting), tokenizer, compute and context. Its 100-hour action-label ablation still uses the full video corpus, and the reported benefit is measured with PSNR and SSIM on 16 steps. It does not establish exact rare-event timing. The authors report unclear or changing inventory items despite the successful 14/16 interactive tasks.

The same paper's SOAR robotics set is 180 hours at 5 Hz, about 3.24M raw frames before the split. It supplies relative 7D end-effector commands and contains both successes and failures. Large, directly actuated motion over 200 ms and state sensors can make some effects easier to see. This is an inference about observability. Small fruit, secure grasp, contact, containment and drawer state are still sparse and consequential. WorldOracle's real-robot tests find a separation between following the arm trajectory and getting the physical outcome right, and picking small fruit is weak even with pixel-aligned action control. CAER's own robot results have metric trade-offs. There is no matched evidence that robotics generally eliminates the failure class.

[Dreamer 4 §§3.2, 4.1–4.3 and Appendix A](https://arxiv.org/pdf/2509.24527) · [WorldOracle §§4.1 and 6](https://arxiv.org/html/2610.18826v5) · [CAER Tables 2–3](https://arxiv.org/html/2608.30897v1#S3.SS2).
