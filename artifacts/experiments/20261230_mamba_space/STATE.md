# Does the 256-dimensional public interface hide a better estimate?

The original [public read](../20261229_spatial_learning/INSIDE.md) is running. For the original direct continuation its first readers have not recovered a useful signed correction. A network can represent information without exposing it to an existing output. With no decoder result on the new private task yet, specify an independent test on unmodified AP1.6 and the earlier direct continuation. Keep the same sensor perturbations, trains, validation and DEV walks. No change to the model. No auxiliary labels for candidate training.

**Read the actual state.** At steps 256, 320, …, 960, use only information through the previous percept. Take the recurrent matrix of *each* body of Mamba-3, every head and every coefficient (6 × 4 × 64 × 64). Resolve the carried key axis into its present rotation frame using the mixer's own angle. No random sketch, only numerical storage rounding. This reads the SSM matrices, not every auxiliary kernel input, moment record, previous action buffer or recurrent angle as an independent feature. Compare to the public output on the exact same dates. Test sub-block agreement, replacement of a future input and movement of the query axes. An additional reading with a pair of histories subtracts out the response on the clean sensor. It is a privileged probe of sensitivity and cannot serve the agent.

**Ask three questions.** What physical movement would return the observer to its earlier position? How large is the error in the reported relation? What vector would correct it? Use fixed lags of 16, 64 and 256, with the correction framed as in the locked public test. Estimate actual self-relative motion separately from motion *error*. A state could carry the former without recognizing an accumulated discrepancy. Compare the displacement with a learned constant and the reported path. For the residual the main comparison remains zero correction. Check the structured state's ability to provide a recoverable correction. For the magnitude, compare against a constant and privileged sensor identity. Keep the trial in which evidence is exchanged between different mazes of the same size and sensor.

**Fit and interpret conservatively.** Standardize each feature on TRAIN only. Use a linear ridge decoder on all matrix coefficients with a standardized mean diagonal Gram kernel, and the same estimator on the other features. Select ridge from a fixed log grid (10⁻⁴ to 10³, factors of 10) by standardized squared prediction error on TRAIN 20. Use all 240 training walks, all 24 validation walks and all 96 DEV walks. Keep an equal number of questions per walk. Paired whole-walk intervals with the same thresholds as in INSIDE. Where a position can be recovered, test specificity relative to other walks and to elapsed time. A positive read needs causal use by the original model to justify an architectural conclusion. A negative one is evidence about the available linear signal in these conditions. Nonlinear, distributed, longer-trained and alternative sensory codes can remain.

### Additional matched controls before extraction

For matched reading of the same dates use the carried matrix, the public output, current activation with the neural recurrence and whole-moment memory reset, and the true measured reference displacement provided to the judge. Fix each forecast date exactly and always take the state before it, stopping the recurrence before the previous command so it is aligned with the direct head. As the positive control, supply the 48 numbers of the existing active state expressed in the current axes and temporal frame. The true change when an entire walk is shown with reference motion is a privileged subtraction, never a feature of the deployed agent. Fit only TRAIN, and choose regularization without any DEV answers. Keep both ordinary and movement-error targets separate even though they are algebraically related.

### A second distinction

The direct model appeared to learn when to attenuate a read even though the single-time public output failed to indicate a useful direction. Its actual uncertainty calculation adds small positive contributions issued on many steps. At lag 256 and the exact same 44 questions per walk, check the ordering of this accumulated scale across instruments on DEV. Compare it with information available in one instantaneous activation. Test the fraction of matched questions for which each version of the route gets a larger prediction than its less impaired copy. Use the true size of the reported movement discrepancy as a reference. No training or fitting of a conversion function. Also give the empirical 95% coverage for the same state and a check of whether predicted and observed size co-vary *within* each impairment type. Discrimination of a persistent sensor condition by accumulation outside Mamba is different from knowing the correction on the present step.

## Earlier public representations

[AP1.6](../20261229_spatial_learning/readable_study-parent.json) · [Direct continuation](../20261229_spatial_learning/readable_study-direct.json) · [Combined update](../20261229_spatial_learning/readable_study-joint.json) · [Local](../20261229_spatial_learning/readable_study-local.json) · [Reader](../20261229_spatial_learning/decode29.py). These are the predeclared 44 questions per walk. They differ slightly in timing from the native fixed-lag and private-matrix tests. Lower mean error is better. The ridge decoder is trained with reliable relative measurements but never modifies its source.

| Source | Mild, 256 steps | Severe, 256 steps |
|---|---:|---:|
| Integrate reported steps only | 45.11 cm | 133.27 cm |
| AP1.6 public output | 45.24 | 133.34 |
| Direct continuation's public output | 45.41 | 133.30 |
| Combined continuation's public output | 45.11 | 132.19 |
| Same weights with the mixers reset before each input and moment memory withheld | 43.76 | 129.79 |
| Combined continuation's 48 active coordinates | 32.65 | 109.25 |
| Local continuation's 48 active coordinates | 32.84 | 110.36 |

The last two are positive controls. The active state's advantage under the combined fit is 12.46 [10.85,14.18] cm and 24.02 [20.76,27.48] cm. The two nonlinear readers achieve 32.9 and 33.9 cm on its mild condition. For the direct continuation, their errors were 45.23 and 45.61 cm. There is little evidence of an accessible correction for the public output. The small severe-drift benefit for the combined public state is weaker than from a fresh state with access to the same sensory comparisons. Recent comparisons can be informative even when Mamba carries no history.

**Error size is different from error direction.** For the same walk, time and view, the ridge estimate of error magnitude put the severe reading above the milder one 50% of the time for the parent, 68% after the direct continuation and 77% after the combined continuation. The fresh control was at 77% for the direct fit and 81% for the combined fit. The actual accumulated uncertainty signal ordered the two 84% and 100% of the time, respectively. But after controlling for instrument and layout its correlation with the remaining log error was only about 0.09–0.11. Reading the noise regime from many emissions and knowing how wrong a particular report is are different abilities. The index of uncertainty is itself a running sum outside Mamba. [Measure](orders30.py) · [Original](ordering_parent.json) · [Direct](ordering_direct.json) · [Combined](ordering_joint.json).

### How long can a disturbance last in the native state?

A larger matrix can represent more distinct values, yet all of its coefficients within one head share one attenuation rate at a step. Check whether the learned time scale is compatible with 256-step relations, rather than inferring useful memory from the parameter count. On the 24 validation walks of TRAIN 20, extract the actual selective transition in every head on the three movement instruments. Report the response of the recurrent matrix to an additive change in that matrix with all *subsequent inputs to this layer* fixed. In the stored rotation frame, its multiplier is the product of the per-token decays. Rotation of coordinates preserves the norm. Verify against the actual GPU transition by injecting a known change and differencing the two resulting carries. Verify short and long horizons, both the head-wise values and the largest one. This estimates direct passive persistence. Recovery through other layers, rebinding via observations and memory, the last key and value carried by the trapezoidal implementation and the ability to extract a useful state through an output are separate issues. A long time constant does not prove use. Do not select or insert a preferred time constant on this basis.

### Can the state supply a correction between two earlier dates?

The principal public and private decode asks for a correction between the present and an old date. Given identical private measurements, test whether the answer is different when *both* dates are old. This is a diagnostic of representation and retention. The two dates are in the past, and the places could be visible again. The [hidden object intervention](HIDDEN.md) separately requires no subsequent visibility. Do not transfer evidence from one claim to the other.

At times t = 256, 320, …, 704, fix A = t − 256 and B = t − 64. These cameras were separated by 192 steps. Use neural snapshots after receiving observations through t−1, t+63, and t+255 to estimate the **same** displacement error A relative to B. Express vectors relative to the observer's latest heading at the read. Training targets use the reference increments only to evaluate the diagnostic, never a position or a name in the agent's input. An omniscient rigid relocalization of the observer by itself cannot improve the distance between A and B. Measure distance error for the corrected vector added to the unmodified A to B report, and also ask the reader directly for a scalar correction to their distance. Separately ask what that distance was. Track the positions of the cameras and the physically relevant correction separately. A more reliable prediction of the typical size of a walk is not enough.

Use exactly the established TRAIN, selection, DEV and same-size exchange, the same solver and penalty grid. Refit each read delay separately. Use the same walk, measurements, dates and amount of data for each delay. Test direct availability in the private matrices, public interface, fresh control and 48-coefficient positive control. The last also admits an exact fixed read without a fit. For ordinary matrix and public readings check both accuracy against no correction and specificity against a different walk. The main question is the signed correction at the first query, and whether distance improves at the two later queries. Use both levels of drift, with walk uncertainty and clean controls. If the raw carry exposes a meaningful result at a later query, condition a reading on the first snapshot, test the incremental information added by a later snapshot and compare with a second irrelevant snapshot. This protocol was set before obtaining any private performance measurements. Reading a state after the fact cannot show the world used it.

### What if a completely untrained set of recurrent weights can do it?

This matters for the claim of a **learned** spatial code. The [earlier random-weight sketch control](../20261228_geometry_belief/RESULTS.md#1-what-the-frozen-world-already-represents) was useful over short intervals. Before reading the new private results, add this conditional control. If AP1.6's full recurrent matrices carry significantly more information than the fresh-at-each-step control on an older motion question, make an additional reading in AP1.6 with ordinary Mamba mixers replaced by the freshly drawn mixers from the 40,017 initialization. Keep the trained sensory input, archive, recurrent normalization, measurement, heading reference, data and interfaces. Replay causally. Contrast on the same inputs via the same decoders and movement assays. Comparison to a blank recurrent state establishes the value of *having a history*, and comparison to the reinitialized recurrence asks whether the trained mixers improve availability over a random reservoir. This is not a test of whether the rest of the system can operate with a random replacement or whether a task can be solved without any learning at all. The experimenter's reader is always fitted.

### One particularly persistent component

[Trained AP1.6](duration_study-parent.json) · [Direct](duration_study-direct.json) · [Combined](duration_study-joint.json) · [Perturbation verification](decay30.py). With future input to a layer fixed, a change to one of its SSM matrices follows a simple product of the observed, data-dependent decays. Direct perturbations in the implementation matched the predicted proportions to better than 0.000001. Across 24 TRAIN-20 walks with the severe motion instrument:

| Retention of an injected change after 256 steps | AP1.6 | Direct | Combined |
|---|---:|---:|---:|
| Strongest head, average | 22.97% | 24.75% | 20.80% |
| Runner up, average | 1.00% | 0.57% | 0.58% |
| Share of heads and start times retaining ≥10% | 1/24 | 1/24 | 1/24 |

In AP1.6, the same strongest head retained about 69% after 64 steps and 1.2% after 768. That head is the second head in layer six in all three variants. There are many recurrent coefficients, but only one of the 24 heads directly holds a large proportion of a raw perturbation for 256 observations. This is not a measure of how much the network remembers. In particular, information can be copied up the layers, re-enter via memory or be amplified by the output, and it need not have been encoded in that head in the first place.

**Specific follow-up set during the first state collection, before the full state readings.** A global linear probe of 98,304 coefficients is data limited. Repeat the signed and ordinary motion test and the two earlier dates on the 4,096 coefficients of that single long-lived component. Contrast with the same size component carrying the next greatest fraction on the same TRAIN panel (third head in layer two). The latter is not intended to isolate a pure time constant, since the input layers and signal also differ. The head choice is based only on observed transitions and a TRAIN-only perturbation, not the direction or availability of the target. Use the same walk splits, standardization, criterion and controls. Interpret as a localization diagnostic, never a claim of causal readout.

## Reading the actual six matrices

[Extraction](private30.py) · [Linear readout](linear30.py) · [Old-to-old measurement](twodates30.py). The 12 requested state snapshots were physically stopped after the percept, before the outgoing command. Across each of these three models, extracting the shortened computation agreed with the corresponding outputs exactly. The largest relative rounding error on the private matrices was below 0.00021 in norm. The unmodified model was trained with accurate geometry. Asking it about corrupted signals is a transfer check.

### Motion and drift differ

In this table every item uses **the same 12 times per walk** and 96 DEV walks. The first three numbers are error in meters in estimating the actual displacement, for three lags, on severe drift. The last two are the error in centimeters **after applying the decoded correction to the reported displacement** at lag 256. Zero corrective information leaves 44.83 and 132.32 cm. A reader with no motion information can still minimize average error by guessing a typical movement. A motion measurement on this instrument beats a blind guess by a very wide margin.

| What the reader sees | Physical 16 | Physical 64 | Physical 256 | Corrected mild | Corrected severe |
|---|---:|---:|---:|---:|---:|
| Mean movement only, no correction | 3.27 | 10.40 | 10.57 | 44.83 | 132.32 |
| Fresh AP1.6 activation | 3.16 | 10.42 | 10.60 | 44.8 | 132.3 |
| Public AP1.6 | 2.57 | 10.02 | 10.59 | 44.8 | 132.3 |
| Private AP1.6 | 1.31 | 9.15 | 10.51 | 44.8 | 132.3 |
| Private, direct continuation | 1.25 | 9.15 | 10.51 | 44.8 | 132.3 |
| Private, combined continuation | 1.25 | 9.13 | 10.50 | 44.8 | 132.3 |
| Active coefficients, same continuation | 3.21 | 10.32 | 10.65 | 33.29 | 110.04 |
| Actual measured path | 0.22 | 0.57 | 1.32 | 44.83 | 132.32 |

[Parent](ridge_parent.json) · [Direct](ridge_direct.json) · [Combined](ridge_joint.json). The 256-step neural correction probes of the individual matrices selected the strongest regularization. A reader trained on all six concatenated matrices has about 98,000 inputs for 8,640 paired training examples from only 240 walks. That is a difficult statistical problem. We check smaller components separately. It would be wrong to conclude there was no information simply because these readers went close to the mean. As a positive control, a linear reader of the combined model's 48-coefficient estimate can recover a large useful correction under the same conditions. It is much less helpful for estimating what the trajectory looked like without access to the motion measurement.

There **is** a signature of the instrument in the matrices. Subtract the state on a copy of the very same walk with accurate movement and estimate the correction from the difference. At lag 16 in AP1.6 the severe movement error falls from 22.4 to 14.7 cm. At lag 256 in the direct continuation this saves about 2.0 and 3.3 cm in mild and severe drift. The counterfactual copy contains the very information we wish the agent could infer. It is never available to the actual model and says little about whether the needed factor is accessible on any single walk.

### Fitting the very same earlier displacement again, 64 and 256 steps later

Mean absolute distance error in cm, severe drift, cameras 192 steps apart, the more recent one already 64 steps old at the first question. The movement difference uses a fresh view of the state each time. No update at all would leave about 69.9 cm of error. A single shift or rotation of the observer cannot improve this score.

| Source | Initial | 64 later | 256 later |
|---|---:|---:|---:|
| [Private, AP1.6](twodates_parent.json) | 69.88 | 69.96 | 70.42 |
| [Private, direct continuation](twodates_direct.json) | 69.88 | 69.92 | 70.10 |
| [Private, combined continuation](twodates_joint.json) | 69.87 | 69.92 | 70.11 |
| Combined, fitted linear read of the active coefficients | 57.90 | 58.39 | 58.67 |
| Combined, native estimate | 59.03 | 60.15 | 58.59 |

The native reading is much better than the original measurement. The change after the first question is −0.45 [−2.23,+1.35] cm. Mild drift gave 18.19 → 17.52 cm with change −0.66 [−1.61,+0.26] cm. Both are consistent with keeping the original improvement. Neither shows reliable additional improvement. The general private state gives some information about a typical inter-camera distance. Even though its distance estimate did better than a constant, exchanging the private history between same-sized worlds usually changed little on this task. Knowing a distance typical of the layout class, knowing the particular place, and knowing the **correction** required for this visit are separate.

### Replacing the recurrent weights changed what I infer from the trace

[Control](reservoir30.py) · [Weights](reservoir_check.json) · [Fresh mixers](ridge_reservoir.json) · [Two older dates](twodates_reservoir.json) · [Paired comparisons](matrix_comparison.json).

For severe drift the private AP1.6 matrices improved over a state reset at every observation by 1.85 [1.77,1.93] m at 16 steps and 1.26 [0.99,1.53] m at 64 steps. At 256 steps it was 0.09 [−0.11,0.28] m. The experimenter's ability to read some previous movement is real. What did **learning** contribute?

I repeated the read with the trained incoming sensory network and surrounding world intact but all six mixer weights replaced by those of a new model. The inputs to the agent were identical. All subsequent changes in its neural activations and recollections were allowed. The new diagnostic was fitted under the identical protocol.

| Lag | Private AP1.6 | Private with fresh mixers | Trained minus fresh-weight error |
|---|---:|---:|---:|
| 16 | 1.31 m | 1.02 m | +0.29 [0.25,0.33] m |
| 64 | 9.15 | 8.24 | +0.91 [0.70,1.12] m |
| 256 | 10.51 | 10.24 | +0.27 [0.09,0.44] m |

The fresh-weight state also lacked a useful signed correction. Score relative to a reset state and ability to read old motion from activations do **not** suffice to claim that learning created a map. Changing the mixer weights may expose features more readily to a linear decoder, and it changes the states seen by the later inputs. The result does not rank the two agents as world models. This is a single replacement draw.

### Reading the most persistent head alone

The head selected purely by its passive time constant did **not** provide the needed correction. In the original parent, with severe drift, estimated physical displacement errors at 16, 64 and 256 steps were 3.03, 10.11 and 10.63 m in that head. The runner-up in layer two gave 2.15, 9.52 and 10.80 m. Neither resolved the 132.32 cm motion discrepancy over 256 steps (132.33 and 132.30 cm after correction) or the 69.9 cm discrepancy between two old cameras. The same two slots after either continuation also gave essentially zero useful correction. This argues against mistaking capacity to retain a persistent quantity for a developed metric and against attributing the global null solely to the number of coefficients in the global read. It does not test nonlinear codes or all possible head combinations.

[Component protocol](component30.py) · [Trained parent](component_parent.json) · [Fresh replacement](component_reservoir.json) · [Direct](component_direct.json) · [Combined](component_joint.json) · [Paired measurements](matrix_comparison_heads.json)

## Close the same question at the end of early development

The direct world trained from scratch did not improve physical placement. Still, after 7,200 updates its most persistent Mamba head retains 85.85% of a standardized matrix perturbation for 256 observations, versus 22.97% in the mature AP1.6 parent and 55.04% in the [new structured world](duration_development-youngjoint.json). At 768 observations it retains 63.26% vs 16.77% in the structured world. [Direct world](duration_development-young.json). The numerical perturbation agrees to within 0.000002 in both. A slow component with no useful signal would explain some of the puzzling dissociation between the public projection and the intrinsic time constant.

Check the **same private and public state measurements** at the end of the independent development experiments. This is a targeted test of whether a better spatial answer emerged inside the new neural computation than came out at the dedicated readout. Use the exact same 240 training walks, disjoint TRAIN-20 selection, DEV, targets, angular normalization, regularization protocol and 12 times as the original readout analysis. These two checkpoint ages, 7,200 updates from a new world and 1,800 as a continuation, reflect quite different exposure. They are not an unconfounded estimate of what time alone does. Use no tuning or new hidden identity task. Repeat the independent comparison on the actual 48 active coefficients of the new structured model, and the same two older time points. Require both drift improvements over both no correction and fresh history before claiming a stronger code. An advantageous difference between an impaired-and-clean pair is still a privileged control.

### Scale on the very same private-state questions

Follow the earlier [instrument ordering check](orders30.py) on the 12 common snapshot dates. On the new direct world the log-error score of the internal state looks useful on severe drift, even though the directed response is poor. Read how often, for an identical trajectory at the same time, the score judges the more severely corrupted tape to be worse than the milder one. Compare to unmodified AP1.6, the old continuations and the random-weight control. Read the true single-history scores, never the deliberately privileged state difference, the current observation control and the cumulative uncertainty the spatial head actually outputs, where available. Report within-walk, within-sensor correlation with the discrepancy as well. This separates estimating the instrument type from knowing the instant's risk. These are descriptive associations on existing outputs. No fitting.

### Result inside the newly trained worlds

[Readout code](private_new30.py) · [Direct verification](inspected_development-young.json) · [Structured verification](inspected_development-youngjoint.json). We recovered a **strong signal about instrument quality**. It was much easier to tell which sensor was unreliable than to tell which way its reading was wrong.

At 12 matched times per walk and a lag of 256, the reported movements were wrong by 44.83 cm in mild drift and 132.32 cm in severe drift. After a linear read from all six matrices of the new direct model, errors were 44.82 and 132.27 cm. In the general matrices of the new structured model they were 44.82 and 132.28 cm. Reading just the most persistent component did not produce a useful correction in either. In contrast the 48 dedicated coefficients in the structured world gave 32.74 and 106.86 cm after the very same kind of readout. [Direct](ridge_development-young.json) · [Its two slowest heads](component_development-young.json) · [Structured](ridge_development-youngjoint.json) · [Its two slowest heads](component_development-youngjoint.json).

The two older dates tell a similar story. In the [new direct world](twodates_development-young.json), distance error under severe drift was about 69.9 cm without adjustment and stayed about 70 cm when decoded from the neural matrices. In the [new structured world](twodates_development-youngjoint.json) the actual spatial estimate had 57.1 cm error at the initial question and 56.3 cm 256 observations later. The difference, −0.87 [−3.12,+1.34] cm, is uncertain. Even the very persistent head does not provide the missing public answer in the tested linear code.

### What the same snapshots *did* reveal

[Ordering and correlations](size_diagnostic.json) · [Code](size30.py). Fit a decoder of log displacement error, with no categorical supervision of sensor type. For every identical walk and time, ask whether it estimates a larger error on the severe tape than the mild tape. This is pairing for evaluation. The read itself sees only one history.

| Source | Parent | Previous direct fit | New direct world | New structured world |
|---|---:|---:|---:|---:|
| Current input with memory and recurrent history denied | 49.9% | 78.7% | 76.4% | 81.3% |
| Public state | 49.6% | 72.9% | 91.5% | 89.4% |
| All six recurrent matrices | 51.8% | 94.7% | **100%** | **100%** |
| Actual cumulative uncertainty | 50.0% | 84.2% | **100%** | **100%** |

This is 1,152 paired questions in 96 walks. They are not 1,152 independent samples. The always-severe ordering is correct about the **instrument level**, even at the 12 questions where the actual severe trajectory happened to have less error than the matched mild one. Within individual severe walks the mean correlations with log error were only 0.071 [0.006,0.138] and 0.092 [0.026,0.158] for the matrices, and 0.155 [0.086,0.222] and 0.182 [0.108,0.257] for the emitted cumulative scale. The synthetic regimes differ in step statistics. A consistent estimate of the regime does not establish a calibrated belief about a particular place. The [earlier instrument-transfer failure](../20261228_geometry_belief/RESULTS.md#8-change-the-instrument-including-how-it-fails) is a reason to keep this distinction explicit.
