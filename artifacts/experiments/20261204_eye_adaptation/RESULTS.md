# Matched learned-eye fine-tune

The learned-eye arm narrowed the original visual gap with the
fixed center, retained its following advantage, and produced a
clear conditional visual gain in the event-enriched panel.
A general win over the center is unresolved. Most of the visual
effect transfers to the same fixed test eye, so the short run
does not establish specialization to the learned eye.

## What ran

All three arms completed 128 updates with 16 streams, 64 steps
per chunk, two microbatches and 131,072 frames per arm. The
starting world was the existing strictly-past-glimpse checkpoint.
The physical tape digests (episode order, time, actions, rewards,
resets) agree across all 128 iterations. The scorer and the
old chooser were frozen. Model perception, belief, denoiser and
outcome weights all moved. The model checkpoint lacked AdamW and
stream state, so all three start with fresh, matched states at
the previous continuation learning rates.

The reset smoke caught a missing first-frame eligibility mask in
the frozen chooser pass. It failed before any training. After the
mask was corrected, all three smoke arms and the full run passed.
Changing current fine input left learned pre-look features
bitwise unchanged in the smoke. The original and core source
pins match throughout training and evaluation. A later edit to
the analysis adds the paired specialization contrast.

| Training eye | Frames | Time over 128 updates | Steady seconds/update |
|---|---:|---:|---:|
| Learned | 131,072 | 13.09 min | 5.91 |
| Previous chooser | 131,072 | 5.83 min | 2.51 |
| Calibrated center | 131,072 | 5.76 min | 2.48 |

All peak CUDA allocations were about 3.07 GiB. Most of the extra
time is the sequential learned-look selection pass. These are
continuation timings, not AP1 throughput estimates.

## Natural evaluation

The shared start and each tuned world are evaluated under the
learned eye, old chooser, and center. Each acquisition history is
carried into the next decision. The 64 episode clips (8,192
steps) and independent 64-episode event bank are disjoint from
TRAIN. Actual motor commands and later visual queries are matched.
The full fine sampler uses the same real next periphery and
lighting across the arms. Two future target draws give the same
weight in expectation to each screen cell. Blind next-map MSE
uses the first native shortcut call from pure noise.

Intervals are 95% episode bootstrap intervals. Visual gain is a
decrease in conditional pixel NLL, in nats per RGB value.

| Natural visual comparison | Gain |
|---|---:|
| Learned eye vs center at the shared start | −0.001530 [−0.002448, −0.000642] |
| Learned world + learned eye vs center world + center eye | +0.002560 [−0.001542, +0.006751] |
| Change in that gap | +0.004090 [+0.000051, +0.008100] |
| Learned world + learned eye vs chooser world + chooser | +0.002510 [−0.000162, +0.005089] |
| Learned world vs center world, both tested with the same center looks | +0.002243 [−0.001926, +0.006571] |
| Extra relative value of the learned test eye in the learned world vs the center world | +0.000603 [−0.000166, +0.001374] |

Both independent full-sampler probes give a positive final
point estimate for the learned arm, with intervals crossing
zero. The diagonal visual advantage over center is concentrated at
night (+0.02759 [+0.02164, +0.03371]). The center leads by day
(learned gain −0.00988 [−0.01471, −0.00524]). Both signs remain
with identical fixed test looks. These are exploratory strata.

The fixed-window monitor G1 at start/64/128 was
0.00187025/0.00188187/0.00186774 for learned,
0.00187025/0.00187304/0.00186952 for chooser, and
0.00187025/0.00190031/0.00188907 for center. The blind next-map
reading puts the learned world ahead of the center-trained
world, while leaving the chooser comparison unresolved.
Cross-world latent MSE uses each world's own encoder, so the
pixel and reward log scores are the stronger common targets.

## Event replay, following and reward

On the independent event-enriched clips, the learned arm gains
**0.03377 [+0.02391, +0.04290]** visual nats/RGB over the
center arm and **0.01290 [+0.00760, +0.01767]** over the chooser
arm. The center contrast is +0.03339 with both worlds tested
using exactly the same center looks. The largest contribution
is at night. The eye–world specialization contrast is only
+0.00044 [−0.00040, +0.00131] on this bank.

On natural clips, anchored to the same 110 previous captures,
the trained learned eye reacquires hostiles with estimated
probability 58.56%, versus 35.73% for the chooser arm and 28.36%
for the center arm. The learned-vs-center difference is +30.20
percentage points [+21.51, +38.21]. Actual sampled reacquisition
is 64.55%, 43.64%, 30.00%, respectively. The learned eye began
at 58.47%, and gives 58.68% when tested in the center-trained
world. The run preserves the eye's following skill.

Overall natural reward log score is unresolved against both
controls. Over center it is −0.001999 [−0.004327, +0.000365]
nats. The conditional benefit on the 80 natural negative outcomes
shrinks versus the start: the change in the learned-minus-center
gap is −0.08430 [−0.15855, −0.01574] nats. The final conditional
gap itself is unresolved. The separate 64 event anchors also
leave reward changes unresolved. This does not confirm retained
reward superiority.

## Decision

The fine-tune gives evidence that the learned sampling
distribution can improve the trained world, especially night
fine-pixel scoring. The natural pooled visual comparison and the
specific advantage of pairing the learned eye with its trained
world are unresolved. Robust following survives, but a general
promotion claim would require replicated adaptation and natural
reward evidence. No longer continuation or AP1 change was made.

The extra mean/scale attribution is unmeasured. The first frozen
attempt reproduced the sampled looks, truth and native-scale log
scores. Its decomposition check was tighter than single-precision
roundoff (maximum mismatch 1.192e-7). After doing the arithmetic
in float64, the event-only retry blocked in host I/O before model
inference and was cancelled. This leaves mean accuracy versus
uncertainty calibration open. The primary matched training and
visual/reward replays had completed independently of this check.

## Files

`run/results.json` contains the full paired matrix with both
probe draws and the day/night and negative-outcome sections.
`run/source_pins.json` pins the source, world and scorer.
Both checkpoints and the full JSONL tape are under each arm.
The original train service (including smoke) completed in 28m26s,
and evaluation in 14m07s.
