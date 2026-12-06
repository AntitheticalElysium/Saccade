# Pac-Man failure audit before the last overnight run

This document records the diagnostic results at the time of this audit. Claude is setting up the separate overnight experiment with v4 and the 1/16 record, followed by the planned eye and CAER fine-tune. The experimental display changes and launch helpers from this audit have been withdrawn.

## Data and objective

| Change from the matched v2 continuation | Paired turn-versus-straight gap | Sampled both commands right |
|---|---:|---:|
| Extra weight on entire decision frames | +0.007 [−0.003, +0.017] | — |
| Extra weight on Pac-Man's affected cells | +0.125 [+0.109, +0.141] | 45/96 vs 33/96 |
| Softened label-free CAER | +0.099 [+0.073, +0.123] | 42/96 vs 33/96 |
| Noise allocation | +0.037 [+0.024, +0.050] | 32/96 vs 33/96 |

The causal intervention is spatial allocation at fixed data and action pathway. The frame-weighted arm increases the prior to turn under both keys. Familiar versus DEV natural turns also respond weakly to the key under the frozen v2 model. Neither experiment presents v2 with the new, balanced, same-history alternatives, so neither measures training from scratch on the full v4 store. V4 has 12,000 such roots and the fixed-budget exposure is 3.02× v2 for successful open-junction turns, 2.02× for reversals, and 2.15× v3 for active release observations. Ordinary lifecycle floors pass, with gains from small preservation margins through larger rare-event changes. The data-only run remains an informative control.

The source checks also scope CAER. Its paper uses a normalized, detached conditional prediction difference on non-dropped clips, and uniform supervision on the dropped ones. The positive local port keeps an additional floor on non-dropped streams and perturbs the denoiser's direct route while holding Mamba's conditioning fixed. The paper tests video-model adaptation, not from-scratch Saccade. It reports both wins and trade-offs, including lower sharpness retention on the camera benchmark. The Dreamer 4 paper confirms interleaved actions, the x-space loss and the signal ramp. Its Minecraft training uses a different tokenizer, scale and viewpoint, so it cannot settle whether spatial weighting transfers here.

[Matched steering pilots](../20261206_steering_culprit/RESULTS.md) · [v4 coverage and packed proof](../20261206_pacman_production/RESULTS.md) · [CAER §2–3](https://arxiv.org/html/2608.30897v1) · [Dreamer 4 §3.2, §4](https://arxiv.org/html/2509.24527v1).

## Separated failures

| Failure | Strongest current evidence | Consequence for the run |
|---|---|---|
| Right-angle action | The same data and ADA-LN route improve with spatial reweighting. | Preserve the clean v4 base and qualify an objective-only continuation. |
| Reversal and release | On the held alternates, soft CAER reverses 11/66 versus 9/66 for control. It releases correctly 46/62 versus 48/62. Paired changes +3.0 points [−3.0,+9.1] and −3.2 [−11.3,+4.8]. | A turn gain alone cannot qualify the demo. The label dose's reversal gain did not transfer at equal strength. |
| Apparent low turn speed | Two native-sampler draws. On 49 draws on which v2 and v3 both turn correctly, median speed is 1.027× and 1.073× truth. Among readable turn draws overall, v3 stops 30 times versus 14 for v2. | Treat wrong direction and stops as steering failures. |
| Straight speed | On 91 common correct straight draws, v2/v3 first-frame median is 0.865×/0.723×. On a single common cohort of 80 readable native three-step straight paths, signed first-step progress is 0.647×/0.495×, and progress over steps 2–3 is 0.968×/1.030×. | The loss is concentrated at the decision frame on this panel. Keep signed straight displacement as a guard and avoid changing global game speed to compensate. |
| Ghost visibility | On 24 independent open-play starts, named appearances and disappearances per frame are 0.036 factual, 0.478 predicted with factual feedback, and 0.517 self-fed. First-step misses are 18.8% in both prediction arms. Later misses rise from 6.3% with factual feedback to 31.5% self-fed. | One-step ghost generation is already weak. Compounding mainly increases sustained omissions on this test. Keep a named-ghost guard, with no display-side persistence repair. |
| READY after death | 24 exact restart frames, one draw per root. The phase reader identifies all 24 factual latents and only 8 predicted ones. The other 16 predictions still read as dying. | A real preceding trajectory is insufficient. Closed-loop robustness or a reader-only change cannot recover this miss by itself. |
| Death onset | The factual phase reader detects 7/24 on the very first engine-transition frame and the prediction detects 4/24. | This immediate visual test lacks a sufficient factual ceiling. Score the visible death sequence and the outcome separately. |
| Frightened on energizer | 18 of 20 factual token positives are also positive in the next-frame prediction. Four further predictions show fright on the four factual-readout negatives in this event cohort. Longer generated event-free controls previously hallucinated fright frequently. | Separate first transition from downstream selectivity. Count late misses and false onsets, beyond positive-event hits. |
| Record mismatch | Replacing the direct v3 record at inference did not rescue the turn. The noise cap preserved much of the recent heading at the first-step error scale, while the accumulated errors are larger and concentrated near Pac-Man. | Qualification of the capped record belongs to the separate overnight experiment. |
| Eye | Frozen learned gaze moves the looks and improves a reward reading. It gives 13→14/96 both commands and 17→12/80 READY. | Keep it independent of the steering candidate and qualify any combination afterward. |

Factual feedback replaces the full previous observation, reward and termination under the same actions and random sample stream. It measures the effect of feeding back model outputs as a bundle. It cannot identify which carry component creates the subsequent degradation. Ghost tracking uses the previously fitted factual-token reader at the same operating point for all three arms.

The follow-up soft-CAER guard gives a positive secondary result on ghost visibility. On 16 paired 16-step play windows, missing factual ghost appearances fell from 26.7% to 17.1%, a −9.5 point change [−18.4, −2.5]. Appearance transitions fell from 0.571 to 0.433 per frame, a difference of −0.138 [−0.271, −0.008]. Against direct pixel labels, the common reader misses one of 779 factual named-ghost appearances with each checkpoint's own encoder. This is a small screen on the existing v2 continuations. Both continuations still score 0/16 for the exact READY phase transition, with factual phase floors of 16/16 and 14/16. First frightened detections are 13/16 under either arm, with three detections on the 16 play controls in each.

[First-step speed decomposition](run/speed_direction.json) · [Signed straight progress](run/straight_horizons.json) · [Held reversal/release](run/held_soft_caer.json) · [Frozen visibility and event replay](run/frozen_v2.json) · [Original event reader checks](../20261206_v3_result_audit/RESULTS.md).

[Soft-CAER ghost and event guards](run/soft_caer_guard_comparison.json) · [Independent factual ghost floor](run/soft_caer_ghost_reader_floor.json).

## Deployment and scheduling

The reboot at about 18:30 interrupted the Craftax CAER continuation before its final save. Its log reaches update 16,100, while the retained checkpoint is from 15,625. The queued paper-form Pac-Man arm has no completed result. The previous system journal ends over 25 minutes before the reboot and cannot establish a cause. The v4 corpus and completed readouts survived. Several CPU probes were concurrent before the reboot. Post-reboot verification uses bounded isolated jobs, and no exploratory arm should share the overnight training GPU.

The earlier data-only smoke completed the first GPU update at each of 64 and 256 steps on real v4 streams, using the v2 configuration. Both had finite losses and gradients and logged peak allocation 2.23 GiB. These warm-up updates used a zero learning rate. This is historical evidence on the loader and update shapes. The display and previous reader fitters now match their use before the audit.

The fresh DEV and FINAL steering panels use the store's exact recorded branches and 48 identical real predecision observations. Before the reboot, the v2 baseline got both commands right on 25/100 and 17/100 over two common-noise draws on the v4 DEV panel. The same reader gets both headings right on 89/100 when given the factual RGB branches. This is a separate reference from the older 96-root panel. Keep the fresh FINAL results sealed until the candidate is chosen on DEV. Primary promotion is a paired gain in both-command accuracy with the named-ghost, straight-motion, reversal, release and event-minus-control safeguards. Refit and qualify the decoder on factual frames for any newly trained checkpoint.

Observed v2 base medians are 2.859 s for 64 steps and 11.803 s for 256 steps, about 10.1 h at the fixed budget before monitor and save overhead. The matched 64-step continuation took 3.125 s per update and the softened CAER one 4.182 s. The observed incremental cost is 34%, or about 35 minutes for 500 CAER updates at that pace. The 256-step CAER cost and from-scratch transfer are unmeasured.

[64-step GPU smoke](run/isolated_gpu_smoke/smoke_64/log.jsonl) · [256-step GPU smoke](run/isolated_gpu_smoke/smoke_256/log.jsonl) · [Fresh sealed evaluator](panel.py).
