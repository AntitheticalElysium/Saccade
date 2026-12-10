# AP1 gaze handoff and runtime experiments

The [10 December follow-up](EYE_AND_MEMORY_20261210.md) tests the learned eye at 100%, identifies a sampling confound in the earlier tail comparison, and measures the optimized trainer with populated, trained four-store memory. The earlier recommendation to cap the first AP1 eye at 40% used the coupled tail counts below. The independent uniform control and actual pure-policy rollouts provide the updated comparison. The original results are retained for provenance.

## Matched handoff

The original warmed eye comes from the frozen Craftax P1.5 past-glimpse run at 1,500 × 1,024 frames. It had seen 6,000 labelled sites under uniform acquisition. The fresh 608-site bootstrap used every crop; later updates compared four. The architecture, AdamW moments, normalizers, replay buffer, recurrent state, and TRAIN stream are restored from that one checkpoint. Each schedule continues for 64 updates in four blocks, refreshing the serving weights at block boundaries. That gives every branch the same 65,536 real frames, 256 new sites and 64 head updates. The uniform control also keeps teaching. Training uses the original mixture sampler. Evaluation shares the uniform choice, exposure coin, learned draw, teacher noise, and recorded action between branches.

The panel uses 736 eligible DEV episodes with recorded terminations, excluding episodes used in the previous evaluation. One random interior window and one ending window per episode provide two views of the same games. Each uses 32 uniform warmup frames and 32 newly acquired looks. Every branch builds its own belief from the actual crops. We score all 32 following reward and continuation forecasts and one independent future visual crop per window. Resampling units are whole episodes. Results are deltas in log likelihood relative to uniform. Positive is better. Visual units are nats per RGB value, and outcomes are nats per step. This measures predictive performance, with one training seed on a frozen world.

| Interior-window comparison | Next visual | Nonzero reward | All-step joint outcome |
|---|---:|---:|---:|
| Direct 40% | +0.00263 | +0.01359 | −0.000064 |
| Direct 80% | +0.00469 | +0.01295 | −0.000847 |
| Ramp to 80% | +0.00454 | +0.01713 | −0.000705 |
| Wait 32 more updates, then 40% | +0.00139 | +0.00677 | −0.000324 |

Direct 40% versus uniform has a visual 95% interval of [+0.00096, +0.00421] and a joint interval of [−0.00144, +0.00136]. There are 1,537 nonzero targets in 599 episodes, with a reward delta interval of [+0.00426, +0.02431]. The 22,015 zero targets have a much smaller change in the other direction, −0.00098 [−0.00230, +0.00041]. The ordinary nonzero gain survives deleting any one episode. The point estimate for terminal continuation on the ending panel is +0.00829 [−0.00149, +0.01889]. The ending visual interval crosses zero. The daytime visual benefit is much clearer than the night benefit. The study leaves the effect of changing peripheral acuity open.

Late-game risk matters for choosing the fraction. Among 2,192 nonterminal nonzero reward targets near episode ends, the direct 40% arm loses over one nat relative to uniform six times, versus 20 at 80% and 23 under the full ramp. Gains above one nat occur 12, 22 and 24 times respectively. This is a descriptive tail check. Higher gaze fractions also produced larger gains on some measures. At a common 80% endpoint, direct minus ramp is +0.00015 [−0.00124, +0.00147] for ordinary visual prediction and −0.00417 [−0.01347, +0.00538] for nonzero reward.

The older 5,000-update candidate was also replayed on the new panel. Its 80% nonzero-reward estimate is +0.01126 [−0.00056, +0.02375]. Uniform scores reproduced exactly in both panel runs. Sampling one eligible event each from 100 random episodes yields a central 95% range of [−0.0316, +0.0586]. The earlier −0.0146 fits in that range. The earlier experiment also used different histories and sampling, so sample variability is a plausible contributor. The old and new results cannot isolate a causal effect of having trained the head longer.

[Matched contrasts](run/paired.json) · [Old head and episode weighting](run/cross.json) · [Tail counts](run/tails.json) · [Lighting](run/lighting.json)

### Matching the 40% endpoint

A second comparison trained with 20% learned acquisition for two blocks and 40% for two blocks. Both branches were evaluated at 40%. The direct switch gained +0.00762 [+0.00107, +0.01521] nonzero-reward nats over that smaller ramp in interior windows. Visual scores differed by +0.00020 [−0.00129, +0.00175]. At episode endings, direct minus ramp gave −0.00689 [−0.01432, −0.00034] for terminal continuation and −0.00190 [−0.00329, −0.00055] on all-step joint forecasts. Each schedule had some favorable readings. The comparisons are exploratory, with no multiplicity adjustment.

The reconstructed 608-site bootstrap head already improved interior-window visuals at 40% by +0.00200 [+0.00028, +0.00374]. The later direct-switch head's additional visual and nonzero-reward gains over that head both had intervals crossing zero. Delaying 40% acquisition by an extra 32 updates gave no demonstrated benefit. Here the world already has mature features. Nothing in this comparison identifies the best release time for a new world. [Warmup and direct transition](run/duration.json) · [Schedule chart](run/schedule.png)

The proposed first from-scratch test uses 2,500 updates of uniform acquisition at 16 × 64. Starting label collection at frame 786,432 gives 433 packets or up to 6,928 sites by the 2.56M-frame checkpoint. Keep the eye learning after bootstrap and evaluate the candidate at its intended fixed 40% share on its own histories. Retain uniform acquisition if the check fails. Keep monitoring reward changes, ordinary steps and terminations separately. The 1% geometric likelihood tolerance corresponds to a one-sided lower bound of log(0.99). [DAgger §3](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf) motivates evaluating induced histories. It uses expert labels and provides no numerical prescription for gaze fractions.

### Changing-world check

The trained four-store P1.5 continuation supplied the world weights. We enabled past-glimpse attention and bootstrapped a fresh look-token head for 700 steps on 608 new dense sites from 152 uniform chunks. Each branch then began with the same world, eye optimizer, stream seed and a fresh world optimizer at 1e−5 before group multipliers. Each ran 16 world updates with four additional eye teaching packets. We scored eight matched 16 × 64 monitor chunks using common uniform fixations. These short continuation losses include the model's own latent targets.

| Training acquisition | Held-out denoising error vs uniform | Next-reward NLL |
|---|---:|---:|
| Uniform | reference | 0.09551 |
| Direct 40% | +0.048% | 0.09590 |
| 20% then 40% | −0.081% | 0.09474 |
| Direct 80% | −0.179% | 0.09519 |
| Ramp to 80% | −0.164% | 0.09523 |

All four denoising differences fall below 0.2% in magnitude. This is a check for immediate damage, with little power to measure long-run co-adaptation or behavior. [Training and evaluation receipt](run/coadaptation.json)

## Speed

The selected opt-in path in [speed.py](speed.py) runs in an isolated process before controller construction. The prediction targets, token counts, four place stores, eight reader sites, model widths, microbatch sizes, joint teaching budget, and sampling distributions are preserved. Native streaming paths are retained. The fused operations have numerical drift under mixed precision.

- Fused adaptive scale, shift, residual gates and SwiGLU forward/backward avoid repeated volume-sized concatenations and scatter gradients. The separate attention experiment fuses query/key RMS normalization and rotation, retaining FP32 through rotation and retaining both original output projections. Overlapping temporal K/V windows are views of one padded tensor. This follows the memory-traffic considerations of [FlashAttention](https://arxiv.org/abs/2205.14135) and the operator fusion approach in [Liger Kernel](https://arxiv.org/html/2410.10989v3). The measured rates below are local.
- Private BF16 linear and convolution weights refresh once per detached eye pass. CUDA graph replay sees the updated values through fixed addresses. The eye also uses fused rotary and modulation code. The attention and eye modules live in sibling experiment directories.
- A selective recomputation trial kept attention outputs in the training checkpoint. Its 64-step mean of 2.118 s was close to the selected path's 2.137 s while peak allocation rose from 3.63 to 3.81 GiB. The default speed experiment omits that additional machinery. [PyTorch selective activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)

The timed runs used a 6 GB laptop RTX 3060, 16 streams, 48 training episodes, and an existing four-store restart fixture with a fitted Craftax look-token head at 40%. They test the real trainer with a different starting world from the handoff comparison. Clocks include active acquisition, sparse labels, forward, backward, gradient clipping and the optimizer. The first update with compilation and the gradient snapshot was omitted. The first native attempts shared the card with the open demo and ran out of memory. The matched rates below were collected after the viewer closed, using expandable segments for both arms.

| Shape | Native | Selected | Native / selected peak allocation |
|---|---:|---:|---:|
| 16 × 64, five warm updates | 3.175 s | 2.137 s | 3.81 / 3.63 GiB |
| 16 × 256, four warm updates | 12.142 s | 8.365 s | 3.52 / 3.24 GiB |

The selected path repeated at 2.134 s over seven warm short updates. Removing the query/key fusion raised the short mean to 2.703 s. Removing fused SwiGLU too raised it to 2.788 s. Detached gaze acquisition fell from 0.439 to 0.362 s at 64 steps and 1.720 to 1.479 s at 256.

Charging steady-state shortcut teaching throughout gives 21.56 h versus 14.68 h. Using the measured early rate of 1.998 s for the first 5,000 short updates gives 14.49 h. A measured full 2,000-window monitor cost 170.18 s, making the projection 14.96 h with ten monitors. Substituting the slowest measured step at each shape gives 15.52 h with monitors. This is a sensitivity calculation. Timings include active gaze even in warmup, and omit dedicated dense bootstrap, the production qualification procedure, startup, full checkpoint and logging overhead, longer-run variation, and the unimplemented motor-training phase. The projection concerns world and eye training.

The first full-update gradient differences were 0.0046% relative at each shape. The first acquired windows were identical. Subsequent changes produced 24 different fixations among 6,144 and 33 among 20,480 respectively. See the separate changing-world test for longer divergence.

### Reproducibility on the trained four-store world

The direct 40% pilot was repeated with each trainer. Each comparison uses 16,384 acquisition decisions over 16 updates. These numbers measure sensitivity to repeated execution and changing weights. They do not establish that either training trajectory is interchangeable with another.

| Pair | Different fixations | First gradient relative difference | Held-out denoising loss, first → second |
|---|---:|---:|---:|
| Native vs optimized | 11.25% | 0.134% | 0.00164390 → 0.00164471 |
| Native vs optimized, repeat | 15.73% | 0.128% | 0.00164175 → 0.00164435 |
| Native vs native | 16.35% | 0.049% | 0.00164390 → 0.00164175 |
| Optimized vs optimized | 9.59% | 0.053% | 0.00164471 → 0.00164435 |

The optimized loss was higher by 0.049% and 0.159% in the two pairs. Gaze disagreement is of similar magnitude to repeated runs. The gradient difference across implementations is larger. Longer-run equivalence remains open.

The [resume exercise](run/resume.json) covered three 64-step chunks and a 256-step chunk, with 7,168 stream frames in total. Synthetic release evidence deliberately activated the eye, so this verifies active state restoration and the shape transition only. The fixture checkpoint was 372.55 MB. Twenty saves at the observed mean would take about 11 seconds. The [repeat measurements](run/coadaptation.json) and [budget](run/budget.json) are reproducible from the saved logs using `receipts.py`.

[Timings](run/timings.json) · [Budget model](run/budget.json) · [Layer checks](run/blocks.json) · [Attention implementation](../20261208_ap1_speed_attention/fast.py) · [Eye implementation](../20261208_ap1_speed_eye/RESULTS.md)
