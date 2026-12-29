# Does the spatial mistake need to teach the general recurrent representation?

[Initial design](LOCK.md) · [Three success levels](PLAN.md). The first matched comparison with the local alternative is complete. Direct expression is training. No motion-gradient-only, fully blocked, second-initialization or readout-only fit has been run. This is a follow-up to a particular difference in the first continuation, not a replacement for the original studies.

## Why test further?

Against the fit with no Mamba contribution to its spatial projection, the combined fit with that contribution showed a split.

| Change from the matched local fit | Severe | Mild | Accurate |
|---|---:|---:|---:|
| Long returns | +0.70% [−0.38, 1.77] | +2.62% [0.63, 4.69] | +9.30% [5.79, 13.26] |
| Ordinary image | −1.48% [−2.40, −0.57] | −4.87% [−6.99, −2.84] | +3.09% [0.75, 7.13] |
| Recently visible | −2.26% | −3.90% | +1.31% |
| Correct placement, points | −0.08 | −1.38 | +0.15 |

The fitted local control has an explicit geometric state and still trains Mamba for the world. It removes the general belief only as a source for updating the geometric estimate and the uncertainty contributions. Removing the same input at inference can be very harmful on the clean sensor even though the separately trained version does better. Resetting the requesting neural states for each input does not damage the combined fit's long returns on the drifting instruments. These findings concern the final forecasts. The physical movement error at 768 steps shows a modest advantage with severe drift. Determine if the tradeoff repeats, and whether spatial errors in training improved the inputs that Mamba offered its reader.

## Second initialization

Run the same joint and local continuations with fresh spatial weights (seed 2227, the other preselected seed in development). Keep the starting Mamba weights, moment records, tape, episode order, image noise, optimization schedule and sample count. Repeat the same 96 DEV walks, ordinary and long returns, private displacement score and movement error. Test each seed alone, and a paired interval across layouts after averaging the two seeds' numerator contributions per layout. A second fit is a check of sensitivity to the spatial initialization only. Never pool the trials as 192 independent environments. Preserve equal draw counts. Give each variant the full trained horizon. If a simpler expression beats or comes within 5% of both active variants' long-return loss under both drifting sensors and loses fewer than 2 points of placement to both, repeat the direct read too. No claim about the sampled space of architectures.

## Distinguish learning from access

Test one additional causal training intervention, at the original spatial initialization. Start with the same joint computation, inputs and losses, including the direct teaching of the spatial estimate. **Detach only the recurrent activation where the spatial update takes it as input.** It is still present in the update. The ordinary prediction and reward derivatives still teach the recurrent core. The measurement objective and the spatial path from the image objective continue to train the head and the local feature encoders. Neither can now pass directly back into the recurrent state through the spatial head. The spatial features are shared by the listener, so indirect changes to the inputs across updates remain possible. This does not freeze the recurrent core, prevent ordinary losses from teaching it about space, or eliminate predictions influenced by a spatial read.

This asks a different question from comparing with an untrained or blocked spatial branch. A demonstration of the need to **teach Mamba via the spatial head** would require a gain over the detached version on both long returns and measured placement, a gain over the local implementation, and loss of function when the relevant carried inputs are denied. Otherwise prefer the narrow interpretation. Test binding and use separately. Include ordinary loss, intact-sensor costs and reward. The primary conditions are unchanged. Verify unchanged forward terms, ordinary recurrent credit, and the actual gradient intervention on a nonzero spatial estimate before running. Verify that the starting weights match. If the detached model passes the original guards against the parent and improves long returns beyond both the joint and local model on the drifting sensors, repeat it with the same second initialization. No canonical integration or motor test here.
