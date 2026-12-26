# Two chronologies of the key

A time-ordered attention mask does not make a predictor strictly causal if the statistics used to represent those items include the future. In the formal causality test, Fields.watching is set to False before the test chunk. In p1 training, it remains True as PlaceMemory.run updates statistics over a microbatch, then uses those new statistics immediately in place queries and motor readouts. Test whether this affects outputs in practice. This test is motivated by a source audit, independent of the registered claims.

Use a recorded, early 64-step maze microbatch with 8 lanes and the saved network. Compute the world training forward (no gradient, no parameter changes) and the actual motor over the first lane. Change only future inputs, with all model draws held fixed, compare earlier outputs. A single command at step j and the corresponding entering command at j+1 change. Test the motor through j and the world's conditioned denoising through j. Also test the last half of one stream's observations as a high-dose control, and an extra reward at the next time. Report maximum absolute differences, mean absolute differences and argmax changes. Verify the input and recurrent paths agree before the intervention. Compare statistics active, disabled, and deferred (same in-memory copies). The test uses actual data with the real footprint of the first block, fresh manual seeds and a CPU numeric reference. The causal test measures one forward pass. Estimating the effect over training would take a separate comparison.

## What happens at checkpoint 1

The [causality fixture](../20261225_grown_together/test_arm.py#L65) disables statistics updates in the tested chunk. [The trainer](../20261225_grown_together/arm/maze/saccade/train.py#L453) enables them. [The current chunk updates the moments](../20261225_grown_together/arm/maze/saccade/model.py#L1024) before [standardization](../20261225_grown_together/asking.py#L78) is used on the past and current queries. Consequently the per-channel centering and spread can depend on later rows in the same chunk. This can occur even with perfectly causal attention and a valid row mask.

I used eight real large-maze streams of 64 observations each, stored poses and fixed draws at the first saved checkpoint. I changed a future reward, the command at index 31 and its next input, or the last half of one movie, in three separate passes. These are stress tests on a saved model's forward computation. They do not update any parameters. Magnitudes are the maximum changes across the first 32 motor scores in one stream, and coarse latent outputs through the same point in all eight streams.

| Later change | Earlier motor, ordinary training | Earlier motor, stats frozen | Earlier motor, stats deferred | Coarse latents in other streams during training |
|---|---:|---:|---:|---:|
| One incoming reward | 0.000337 | 0 | 0 | 0.00000668 |
| One action | 0.000386 | 0.00000095 | 0.00000095 | 0.00002118 |
| Last 32 video frames | 0.003906 | 0 | 0 | 0.00029016 |

There were zero top-choice changes in these comparisons. The small residual with a changed command also affects the original recurrent path by about 0.0000012 in the CPU reference. The single-reward experiment has zero such residual. The before/after difference is demonstrably nonzero during training and small at the measured checkpoint. It would take an actual retraining comparison to estimate the long-run effect. This is a training-only timing problem. It gives no reason to discard the held-out measurements.

**Recommendation.** For each update, read against the incoming, fixed means and spreads. Collect the pending observations and apply the updates in their original order once every consumer, recomputation and backward call is finished. With the statistics edited in my process only, deferral reproduced the same final running statistics and removed the earlier reward dependence. This is a forward check within a microbatch. Exercise the real multi-microbatch trainer and resume path separately before integration. Add a time-shift test with observation enabled and a second stream as a negative control. For newly arriving fields, define a neutral scale for the first use. Do not initialize from the unresolved future of the step being graded.

[CPU replay](timing.py) · [Raw scores](timing_1.json)

## Checkpoint 2

With the numerically corrected CPU recurrence, changing a future command, reward or movie moved the earlier motor logits by maxima of 0.00094, 0.00131 and 0.00239. Zero top choices changed in each test. The earlier belief itself stayed exactly fixed. Both freezing and deferring the statistics made **every tested earlier motor and denoiser output bit-identical**. The end-of-pass statistics under deferral exactly equaled those from the ordinary observing pass for the same data. This test uses one microbatch from the first block at each age. It does not estimate the cumulative effect of training with the fix or guarantee bit equality on the original GPU kernels.

[Precise replay](timing_precise.py) · [Scores](timing_2_precise.json)
