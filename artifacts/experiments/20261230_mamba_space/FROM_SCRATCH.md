# Co-development from the first observation

[Decision and dose](LOCK.md) · [Numerical tests](DEVELOP.md) · [Exposure audit](audit_development.json) · [Trainer](develop30.py) · [Judges](assess30.py)

**Starting from scratch changed protection of clean observations and the strength of the active update. It did not make the generic output learn a useful signed correction in this training interval.**

Both models started all the world's weights afresh. All six ordinary mixers, their three rounds of moment retrieval, perception, the learned projections of the fixed S4D record, the denoiser, world outcomes, the spatial read and write, and the spatial estimator were trainable. In one the 48 numbers expressing the correction are produced anew by a linear read from the general post-percept Mamba output. In the other 48 numbers persist and are updated according to the discrepancies at the two proposed dates, with input from Mamba. The observations, choices, measured steps, comparator, training questions and learned uncertainty calculation are shared in form. All use the measured path as their base. The comparison is between the **two systems**, not exclusively their recurrence. The structured version also has more direct access to individual observations and timing.

Both took 7,200 optimizer steps, seeing the same 960 distinct TRAIN walks, each under three instruments, 960 frames each. The first 120 groups repeated the short experiment's exact data order. All controlled first-step losses agreed exactly. The end measurements use the same fixed uniform eye tape, four flow draws per view and 96 DEV walks, each kept intact. This is 2,764,800 exposures (10.8% of AP1.6's frame budget, 7,200 vs 15,625 optimizer steps). It is an early-development experiment. There is no learned eye schedule, motor, new policy data or long 256-step training phase. We use calibrated local range, two geometric surface comparisons derived from sensed evidence, and accurate recorded relative steps as the training reference for the artificially impaired movement instrument. These conditions do not establish a solution for uninstrumented monocular video.

## What happened to movement and the recalled rays?

At 256 steps the first three columns are error in centimeters. The last three show the percentage of 9,944 old surface reports that landed in the correct image patch. Lower error and higher placement are better. The row for unchanged reports represents no learned relocation. It is not a visual forecast baseline.

| Age and estimate | Mild | Severe | Clean | Placed mild | Severe | Clean |
|---|---:|---:|---:|---:|---:|---:|
| Leave reports alone | 44.92 | 132.59 | 0.00 | 44.86 | 17.99 | 99.95 |
| [Direct, 1,800](effects_development-young-120.json) | 45.21 | 132.65 | 6.24 | 43.46 | 17.40 | 83.23 |
| [Structured, 1,800](effects_development-youngjoint-120.json) | 32.67 | 109.48 | 2.09 | 53.50 | 22.29 | 97.01 |
| [Direct, 7,200](effects_development-young.json) | 45.53 | 132.69 | 9.17 | 44.65 | 18.08 | 88.46 |
| [Structured, 7,200](effects_development-youngjoint.json) | 30.75 | 106.29 | 0.82 | 53.54 | 22.83 | 98.82 |

At 7,200 updates the structured advantage over the direct model is 14.78 [13.11,16.55] cm on mild drift, 26.39 [23.32,29.62] cm on severe drift. At lag 768 these gaps increase to 32.35 and 51.98 cm. Placement compared with unchanged reports improves by 8.68 [6.95,10.34] and 4.84 [3.36,6.31] points. Against accurate movement the cost is 1.13 [0.88,1.38] points, within the two-point allowance. The direct estimate costs 11.49 [10.46,12.54] points there.

The direction of a predicted change matters. On severe drift the direct correction had a mean component of just 0.23 [0.06,0.39] cm toward the true displacement error. The corresponding advantage over an exchanged walk was 0.01 [−0.20,+0.22] cm. The active correction had a component of 39.18 [35.76,42.74] cm toward the error and a 38.78 [35.24,42.46] cm advantage over exchange. [Direct](direction_development-young.json) · [Structured](direction_development-youngjoint.json) · [Method](DIRECTION.md).

## Did the actual world use the estimated shifts?

At each final question before seeing the returning image, apply the shift or keep the denoiser's memory confidence exactly as produced but set every shift to zero. Also compare to no spatial read. This fixes all other model state. Estimate relative error on 6,928 returning patches. Negative means the unaltered model helped. Use only comparisons **within** the same encoder.

| Age | Estimate | Real shifts vs zero, mild | Severe | Clean | All spatial evidence vs none, severe |
|---|---|---:|---:|---:|---:|
| 1,800 | Direct | +1.27% | −0.10% | +0.90% | −0.54% |
| 1,800 | Structured | −4.02% | −3.36% | +0.18% | +5.88% |
| 7,200 | Direct | +1.29% | +1.95% | +0.63% | −9.40% |
| 7,200 | Structured | −7.12% | −1.61% | +0.07% | −11.54% |

In the older structured model the mild benefit is 7.12% [4.72,9.57]. On severe movement it is 1.61% [−0.19,+3.39], unresolved. Removing *all* spatial evidence is harmful in that older model, even under severe drift. Earlier at 1,800 the shifts helped over confidence alone under severe drift, but the early world had yet to benefit convincingly over withholding spatial memory entirely. The direct model also used memory at 7,200. That is distinct from gaining from its estimated shifts.

The reward forecast in the structured arm costs 0.00040 [−0.00029,+0.00111] nats against the direct model on severe drift. A difference unresolved at this sample size does not certify a 5% noninferiority margin. Do not use raw latent errors between these models as a proxy for relative visual quality.

### Speed and scope

Logged training time including measurement and save overhead was about 175 and 176 minutes respectively, in separate runs. Peak allocated device memory in the logs was about 2.31 GB. These figures are not timings of a production AP run. The separate four-stream trajectory diagnostics emitted allocator retry warnings and completed. [Direct trajectory](learning_development-young.json) · [Structured trajectory](learning_development-youngjoint.json). Both models trained once. Confidence intervals cover variation across walks, not across initializations.

## Which part of the joint system carried the successful estimate?

To check the route from Mamba to the spatial answer, keep the ordinary image and motion sequence and alter only what the spatial calculation is allowed to use from general belief. At 7,200 updates and severe drift, the difference in 256-step position error with the intact model vs suppressing its general neural input was +0.18 [−0.11,+0.47] cm. Suppressing all but the current neural input and the sensory record gave +0.41 [−0.08,+0.91] cm in that comparison. Both are small relative to the **26.30 cm** saved by the complete spatial estimate over the unadjusted path. Omitting the three moment reads within each block changed error by about 0.05 cm. The mild comparison against zero general input was +0.27 [0.11,0.42] cm. On clean motion the direction changed, with small benefits of the intact model. [Full matched interventions](effects_development-youngjoint.json).

This rules out the inference that the large motion gain must have been supplied by general neural history. The learned sensory comparison and its persistent 48 coordinates remain available in these tests. The shared Mamba could still shape what is learned, especially the decoding of past images or reliability. The control does not remove all of Mamba from Saccade. The [two old sites](REPEAT.md) and [effect of the newer measurements](DEEPER.md) need their own tests.

## Put every spatial answer into the same visual world

[Common-receiver code](recipient30.py) · [Mild](common_development_good.json) · [Severe](common_development_poor.json) · [Accurate](common_development_clean.json). I inserted just the displacement fields at the final questions of the *original AP1.6*. The original forecasts, old cameras, old visual codes, uncertainty, periphery, context history, gaze, sampling noise and all other computations remain identical on the paired questions. The pass without a shift uses the same constant contribution of 0.000337734 per step as all ten transferred estimates. The no-spatial-read and untouched file controls reproduced the corresponding saved screens exactly.

| Position estimate transferred | Error change vs zero shift, mild | Severe | Accurate |
|---|---:|---:|---:|
| Direct, 1,800 | −0.14% [−1.42,+0.99] | +0.63% [−0.23,+1.52] | +1.46% [+0.45,+2.61] |
| Structured, 1,800 | −6.27% [−8.09,−4.53] | −5.74% [−7.69,−3.82] | +0.30% [−0.04,+0.67] |
| Direct, 7,200 | +0.30% [−0.59,+1.23] | −0.43% [−1.22,+0.38] | +1.46% [+0.39,+2.61] |
| Structured, 7,200 | −7.01% [−9.23,−4.84] | −6.82% [−9.07,−4.65] | +0.05% [−0.16,+0.27] |

Using the structured answers at 7,200 also lowered ordinary error by 4.64% under mild drift and 3.61% under severe drift. Accurate ordinary error changed by +0.13% [−0.01,+0.31]. The fact that an independent visual learner can use these shifts is evidence for the quality of the corrections. This is not a statement that a complete new model beats the old one in ordinary play.

**Why keep both comparisons?** With severe drift, the original AP1.6's returning-patch error multiplied by 1,000 falls from 164.97 to 63.74 just from applying a constant uncertainty rule. The learned direct shift produces 63.46. The learned structured shift gives 59.39. With accurate movement the same constant uncertainty changes 14.33 to 34.83, and adding the structured shift gives 34.84. It would be a serious misreading to credit the full 164.97 → 59.39 to positional correction, or to recommend this constant uncertainty for deployment. It isolates an effect that is otherwise easy to miss.
