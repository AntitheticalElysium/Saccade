# Can Saccade learn geometry from fallible memories?

**Let the belief revise what an old view means for today's geometry. Keep the original observation.** I would add a small spatial state to the belief and let Mamba learn to use and update it. I would not ask the public belief to replace the archive, or assume the present Mamba already contains an independently usable layout.

[Forward pass](FORWARD.md) · [Biology and related models](DESIGN.md) · [Reproduction](REPRODUCE.md) · [Paired wall examples](passages.png) · [AW1.6 and dream controls](../20261228_aw16_review/CURRENT.md)

```text
                              slow weights
                      learn from many journeys
                                ↓
 before a view   original report s + the present belief's interpretation
                             ↓
                      projected evidence → forecast

 after the view  signed discrepancy with earlier views
                             ↓
                  update the active spatial estimate
                  append one unchanged record
```

The most important distinction is **what depends on what**. Moving the camera can improve an old landmark's estimated bearing and distance. A single rigid camera motion cannot change the inferred distance between two landmarks. We tested both.

**Decision from the final 72-walk check, §20.** At the last checkpoint with the published eye, interpreting positions and weighting evidence saved 12.15% under milder drift and 3.02% under severe drift in forecast error for returning places versus reliability weighting alone. Reliable motion matters much more than the choice between two ways to express a relative estimate. Against leaving accurate locations alone the gain reversed to a small cost of 0.44%. The first 24 walks and the other 72 are reported separately. [Predeclared comparison](CONFIRM.md) · [Confirmation scores](confirmation_results.json)

### What the distinction buys us

- **Evidence, §14.** In 56 pairs of simulated mazes with one wall changed and the same intervening walk, the trained world usually anticipated the change on returning. Nearly the entire effect came back by exchanging the spatial records alone.
- **Interpretation, §§16–20.** Two estimates trained from measured relative motion change where an earlier observation belongs and how much it should count. The final experiment uses the fully trained world and its published eye. Each prediction is made before the new view, using the very same past in all seven alternatives.
- **Understanding, §§4 and 9–13.** Once two objects disappeared, restoring reliable movement helped locate them relative to the observer. Reliable improvement in the distance between those objects did not replicate. Some of the old errors were observable from later overlaps. The learned correspondence often missed their direction.
- **Where to put it, §§2, 3, 7 and 12.** I wrote geometric evidence into Mamba's actual carried matrices. A separate 48-number state did about as well and respected a change of reference axes more closely. It models an adjustment to the reported trajectory. Removing the original location records and making active state carry the trajectory itself lost too much precision.

The experiments used isolated CPU processes and recorded actions. No recommended command or navigation label supervised spatial learning. Reliable relative motion and artificially degraded measurements provide the teaching comparison. The final world experiments have measured depth in real history. These are development diagnostics on recorded walks, without an end-to-end localization fine-tune, independent FINAL evaluation or learned navigation score. The [initial questions](PLAN.md) and individual follow-ups preserve unsuccessful tests. I left the source and checkpoints of the running projects untouched.

## 1. What the frozen world already represents

The numbered 20% snapshot has 5.12M frames, three rounds of moment retrieval and an unqualified eye. I fixed one uniform gaze tape per trajectory. The CPU implementation follows [the exact staged package](../20261227_ap16_mazes/arm/maze/saccade/model.py), with the unrounded reference recurrence. I replayed 240 TRAIN walks, held 24 other TRAIN walks for stopping, and evaluated 96 DEV walks. Two probe fits. The same observations were used in each comparison. Neither a motion sensor nor the sensory record is the whole belief.

**Address intervention.** I changed the archived camera geometry while holding the visual observations and measured body steps fixed. Maximum camera perturbations were 15.58 and 24.48 m. All sampled Mamba outputs were unchanged, including the pre-command state. The current code gives Mamba the movement and remembered moment, without the coordinates used by the spatial reader. A command edit affects subsequent predictions and leaves the earlier prefix untouched. Replaying the allowed moment keys reproduced the belief exactly. [Implementation](native.py) · [Values](inert.json)

| Information given to a diagnostic | Motion 8 back, m ↓ | Motion 64 back, m ↓ | Long-invisible non-goal bearing error ↓ | Correct non-goal assignment ↑ |
|---|---:|---:|---:|---:|
| One observation, body and instruction | 0.87 | 9.75 | 77.0° | 50.3% |
| Public belief | 0.66 | 9.49 | 79.7° | 50.0% |
| Internal matrix sketch | 0.36 | 5.83 | 67.6° | 51.9% |
| Same sketch, external recollection off | 0.36 | 5.78 | 67.8° | 50.2% |
| Fresh mixers, trained sensory inputs, recollection off | 0.40 | 4.93 | 65.0° | 50.3% |
| Measured path, goals and reward history, no images | 0.20 | 1.05 | 44.1° | 54.7% |
| Supervised recognition on the stored codes, range and motion | — | — | 1.1° | 100.0% |

The internal sketch is a fixed random projection of the six recurrent matrices, in their current rotation frames. It is 1,152 numbers. Down-projecting it to the public belief's 256 numbers raises 64-step position error to 8.62 m. Fresh mixers share the trained input projections. Their performance means recurrence and probe capacity alone explain some impressive readings. The no-picture control already has the past steps composed in the current body frame. It can exploit the geometry of the recorded behavior and the history of requests. It is a shortcut check. The learned agent never receives this precomputation.

The bearing test uses 17,018 non-goal items. The assignment test uses 5,979 pairs in 74 walks after excluding the goal. Both objects had a prior sighting of at least 25 pixels, were entirely absent for at least 65 steps, and were separated by at least 60 degrees. Given two predicted directions, does the correct allocation to the two actual directions beat the reverse? The public belief gave 49.98% [48.71, 51.24]. The sketch gave 51.92% [50.29, 53.61]. With the task below this small edge is unconvincing as evidence of object identity. The sketch also helped with nearby occluded geometry. For older rear walls sampled by sparse rays, even a one-frame reader beat it in log loss, and the most conservative 65-step frustum subset has only 118 eligible tiles. [Survey](survey.py) · [Decoder](decode.py) · [Inner-state check](inside.py) · [Trajectory controls](trajectory.py) · [Full tables](native2_plus.json)

**Swap the two objects.** I reran the actual simulator in the software renderer, exchanging only the target materials in the old views. I checked poses, physical commands, rewards and factual renders. When the original episode had requested one of the objects, the prompt color was changed to keep that goal attached to the original physical object. On the primary subset neither color had ever been requested. Nothing else differs there. Of 1,374 possible paired times, 1,361 survived an exact identity check on the last 65 rendered images. The strict subset has 404 paired times across 24 walks. The probe never fitted an exchanged example.

A preference that follows the identity must reverse when the colors are exchanged. Average accuracy across both versions was 50.00% for the output, 49.94% for the sketch, and 99.38% [98.34, 100] for the supervised recognition control. Getting **both** versions right happened about 0.37% of the time for either recurrent readout versus 98.76% for the control. This control uses a diagnostic learned color detector, every stored peripheral code and lighting code, nominal ranges, and integrated local motion. It tests recoverability with identity access supplied. This is neither AP1.6's native object reader nor an AW1 motor result. [Panel](panel.py) · [Rendering](recolour.py) · [Replays](twins.py) · [Paired analysis](paired_state.py) · [Detection check](twins_positive.py) · [Results](material.json)

## 2. Can an active state reconcile conflicting old evidence?

I selected 3,400 real return moments with two supplied older cameras that shared visible structure with the new view. I displaced each old camera independently by about half a meter per axis and kept heading correct. The matching signal is computed from the damaged positions and the two sets of camera measurements. It receives no correct match label. The **selection** of two useful views is a substantial advantage. The teacher can compute the desired displacement from the trusted recorded motion. We held some rays out of the comparison and tested what happened to their associated addresses.

| Where the answer comes from, 8 steps later unless immediate | Mean error with measured range | With range learned from RGB |
|---|---:|---:|
| Trust the original file | 62.7 cm | 62.7 cm |
| Small learned comparison, immediately available | 31.1 cm | 41.3 cm |
| One present shift from the public belief | 51.1 cm | 54.2 cm |
| Per-source shift from the public belief | 46.5 cm | 51.0 cm |
| Whole location from the public belief, coordinates hidden at query | 97.0 cm | 99.2 cm |
| Per-source shift in the protected matrix | 35.3 cm | 44.0 cm |
| Whole location in the protected matrix | 62.7 cm | 66.7 cm |
| Whole location with cue overlap accounted for | 46.6 cm | 51.3 cm |

**Why we rejected the first success.** Optimizing the last mixer for geometry alone moved the public belief by more than its original norm and raised next-reward loss by about 3 nats. An agent suffering that change could not use the result. Freezing all AP1.6 weights and teaching a narrow write into the actual recurrent matrix reduced relative public-state movement to 0.044% in the measured-range conditional case. The mean forecast loss there moved from 0.00411493 to 0.00411511 nats, on a panel with 47 immediate rewards. The camera sequence and the lower activations were fixed for this intervention. This measured the local computation. Full feedback is a separate experiment. [Plan](INTERPRETATION.md) · [Calibration](immediate.json) · [Failed adaptation](binding.json) · [Protected update](CARRY.md) · [Scores](carrier.json)

**What is really in the state?** Four heads each have a 64 by 64 matrix in the last mixer. For each head a pair of orthonormal learned bases reads a small area as a 2 by 24 array. A write takes the product of a projected discrepancy with the old sensory cue and adds it in these same directions. We also tested updating by what the fresh estimate changes relative to the current response. The ordinary state dynamics still act on what was written. No extra copy of the current world is needed for the inference step. Under fixed lower inputs, the increment's contribution to the state can be computed exactly by superposition. A literal replay through the mixer checked this computation. Its training shortcut never enters the live readout.

- The **conditional** reader returns a change to apply to the old file, with 35.3 cm [34.6, 36.0] error at eight steps. With no comparison, error returns to 62.7 cm. Binding the comparison to the wrong cue produces 72.5 cm error. Supplying the view of a different physical maze is worse at 74.2 cm. Removing the comparison for just one observation changes that answer by 42 cm and its companion by 10 cm. The interpretation changes relative geometry. The average absolute distance error between two old cameras drops by 21.6 cm [20.5, 22.7], which no shared rigid motion could accomplish.
- The **direct** reader gets the two proposed coordinates and signed comparisons *at update time*, then must hold their relationship in one state. At read time it gets the old cue and no coordinate. Similar simultaneous questions interfere. Correcting for cue overlap with a regularized two-by-two solve improves that read by 16.1 cm, and by 39.5 cm when absolute cue cosine exceeds 0.3. The gain vanishes for nearly orthogonal cues. This control changes the write, not the old observation. It lowers inter-camera distance error by 8.3 cm [6.2, 10.3]. The conditional version benefits too, reaching 32.2 cm. [Computation](overlap.py) · [Results](overlap.json)
- Neither assay says that the correct old key would be discovered from an arbitrary question. The direct read addresses an old camera in the reference frame of the observation that supplied the evidence. The result does not mean a color prompt alone retrieves that location.

## 3. Is a cue based on appearance the right cue for geometric error?

The controlled transfer initially failed on continuous walks. The old cameras now have to be selected from the noisy trajectory, by camera separation and viewing direction. No one supplies a matched earlier visit. Under the poor instrument and learned ranges, the selected cameras' average position error fell from 1.34 m to 1.21 m. The independent old-cell score only rose 0.22 points [−0.60, +1.06]. Simply adding every discrepancy on every step lost 8.96 points. The same visual content can recur at dates with unrelated errors in pose. Consecutive observations of different content can share nearly the same error.

**Change the question.** Preserve the same sensory evidence and let the old observation's time inform the current interpretation. The rule is taught through the relative motion between cameras on the actual recorded path. It sees neither an object name nor the correct target cell. It learns which comparisons to trust and how far they affect other moments. It updates on real observations only. Even a correct clock cannot tell where a wall is. It is the association of time with the signed discrepancy learned from actual views that matters.

The independent DEV panel has 11,349 surface returns. The reference geometry can put an earlier ray within 25 cm and in the right cell for 9,944 of them. We use that fixed denominator, choosing the latest qualifying source, and ask before the new view can inform the state. The nominal fixed-extrinsic planar replay missed five of those at cell boundaries; all five remain in the denominator. No gate uses the true correspondence. [Walk plan](WALK.md) · [First failure](walk.json) · [Projection check](projection_check.json) · [Revised comparison](RELIABILITY.md)

| DEV, range estimated from images | Filed positions | One shift for the whole past | Adjust by visual similarity | Adjust by time | Time with calibrated trust |
|---|---:|---:|---:|---:|---:|
| Poor odometry | 17.81% | 19.92% | 17.54% | 22.15% | 22.08% |
| Better odometry | 39.10% | 43.11% | 38.29% | 47.53% | 47.10% |
| Accurate motion | 71.67% | 68.80% | 70.43% | 67.72% | 71.25% |

Time versus one common shift gained 2.24 points [1.11, 3.39] under poor odometry. That is a paired difference on the same records. In two fits the emphasis went to the long-lived recurrent head. Corrections reached records that never received a direct update. This is a small learned estimate of errors along a trajectory. It is not an entire reconstructed maze.

**The host comparison changed my recommendation.** An alternative with 48 evolving numbers, the same signed evidence and timing rule and a fixed per-step discount taken from TRAIN (0.98706) scored 22.04%. Its difference from the in-layer version was −0.12 points [−0.33, +0.09]. Removing ordinary Mamba activity from the estimate made little difference. Permuting the time labels consistently at both write and read preserved identity but broke the neighborhood structure. It fell to 18.86%. Removing discount without refitting scored 20.07%. [Fitted models](confidence.json) · [Interventions](attribution.json) · [Causal equality](confidence_check.json)

**Generality within this simulator.** For the calibrated time read versus original filing, the first 48 other probe walks yielded +3.53 points under poor odometry, +5.24 under better odometry and −0.48 with accurate motion. On a separate 48 walks with frequent full turns the corresponding figures were +4.01, +8.54 and −0.21. These came from 4,864 and 4,967 eligible rays respectively. The calibration had been chosen on a separate TRAIN subset and was carried unchanged. Its ten coefficients use the proposed shift, strength of the spatial state, and running statistics of the comparisons. With the same numerical fitting, using only the instantaneous signals cost 1.39 points on accurate DEV motion instead of 0.42. An earlier poorly scaled optimization also understated what the simpler read could do. [Calibration](TRUST.md) · [DEV](trust_dev.json) · [Probe](trust_probe.json) · [Turning](trust_turns.json)

## 4. The test closest to the original question

Hold the old sensory reports fixed. Stop using a landmark once it disappears. Can observations of *other* places make its location more accurate? The diagnostic vision reader supplies identity. A comparison is isolated if no old camera selected during that interval contained even one pixel of the item. This selection is made by the judge. The learned correction has no access to it.

Under poor movement and estimated ranges, 9,231 isolated questions on DEV gave 1.589 m error when the estimate at disappearance was held and 1.526 m after later evidence. That is a 6.4 cm gain [3.7, 9.1]. The same question expressed in angle had an unresolved gain. It is possible to give a better answer just by improving the estimate of self. [Hidden conditions](HIDDEN.md) · [Measurements](hidden.json)

**Make the test invariant to a shift of self.** I modified the question to use the difference between the two dates' codes. In the raw field this enforces reversibility and additive consistency of relative translations at a fixed belief. Each observation now constrains both ends of a journey. This is the geometric form of the test. A later nonlinear reliability multiplier need not preserve the algebra exactly. I also gave the field the option of persisting independently of ordinary decay. Four matched fits per seed isolate the two choices. [Two-endpoint design](RELATION.md) · [Results](relation_dev.json)

| Poor motion and estimated ranges | Distance error in original reports | Error when both gone | Error after further experience |
|---|---:|---:|---:|
| DEV, 9,397 questions | 1.046 m | 0.927 m | 0.889 m |
| Other walks, 8,872 questions | 0.987 m | 0.879 m | 0.885 m |

The rows use the persistent two-date estimate. On DEV it improved separation by 3.8 cm after both disappeared. In the strict subset where no later comparison opened either landmark's images, +7.2 cm [3.2, 11.4]. Neither finding replicated on the other walks. The latter result became −3.1 cm [−7.4, +1.1]. The broader replication gave −0.6 cm [−3.1, +2.0]. One question per pair and gap gave +0.9 cm [−0.5, +2.4]. Letting only the clock change did not explain the difference. The extra walks still show an improvement of 10.2 cm [4.5, 16.0] relative to the uncorrected reports. Much of that benefit was available by disappearance. [Follow-up plan](TRANSFER_HIDDEN.md) · [DEV](landmarks_dev.json) · [Other walks](landmarks_both.json)

**What if only the later motion becomes much more reliable?** I kept the motion, imagery, decisions and rewards identical up to a chosen boundary, then made subsequent displacement readings accurate for one branch. Neither landmark could reappear. Across 988 eligible queries in 48 contributing walks, the observer-relative error fell by 44 cm [15, 78] versus continuing the degraded motion. Inter-landmark distance error improved by 2 cm [−4, 7]. Relative to holding the interpretation at the boundary, the latter change was 1 cm [−7, 8]. Even a generous diagnostic that handed in correct translations at sufficiently overlapping comparisons gave a wide interval. These are repeated questions about 130 distinct within-walk pairs. They do not support a conclusion about an unlimited internal map. [Intervention](RESURVEY.md) · [Values](resurvey_all.json)

## 5. Confidence should vary with the journey

Three things changed in turn. First the agent learned a small confidence read. Second, we gave a motion estimator an interval to assess, with learning only through the predicted position. Third, we scored the **uncertainty of that same displacement**. Fitting the rest of the world longer was never part of these tests.

**Unexpected change halfway.** The original calibrated read mostly respects a healthy odometer on walks which are healthy throughout. When a degraded sensor became accurate, it still intervened on 89% of the proposed change on average for pairs whose latest eligible source and return both occurred after recovery. Its error on those 1,705 opportunities increased the miss rate by 10.12 points [6.81, 13.49]. In the very same walks, on returns to *earlier* files, using the interpretation gained 5.07 points. Resetting the entire spatial estimate at the transition would discard useful information, even if the agent knew when to do it. [Controlled sensor change](instruments.json)

**The smallest discriminating change.** Each real step contributes a learned nonnegative number from the reported motion, commanded action and local alignment of consecutive views. File its prefix sum. The difference between the totals at two times estimates how much uncertainty could have accumulated on just that part of the route. Nothing tells the agent which sensor it has or when it changes. A recent-only version has the same inputs, but estimates the whole interval's reliability from its most recent history. The first comparison used only the absolute error of predicted displacement. Changing the experience to include switches without changing the loss did little. Scoring a two-dimensional Student distribution on that same recorded movement trained the uncertainty much better. The scalar scale squared is an accumulated positive output plus a one-centimeter scale floor. It is an experimental assumption about the teaching measurement. [Exposure](EXPOSURE.md) · [Likelihood](PRECISION.md)

| Training and read | Later-only change after sensor recovery, original 48 walks | Other 48 walks with earlier or later recovery |
|---|---:|---:|
| Original comparison history | −10.12 pp | −8.72 pp |
| Interval, absolute error, stationary training streams | −8.71 pp | −7.06 pp |
| Interval, absolute error, changing training streams | −7.92 pp | −6.32 pp |
| Recent history, likelihood, changing streams | −5.81 pp | −3.43 pp |
| Interval, likelihood, changing streams | −0.21 pp | +0.03 pp |

These are changes in correct placement against the same unaltered filing, with estimated distances. The second panel had 1,559 such questions in 48 worlds. The same fitted rule still helped by 6.85 points on records that predated the switch. No record had to be overwritten or globally forgotten. The near-zero number means avoiding harm, not improving an already accurate trajectory. [First switches](density_change_sensor.json) · [Later check](density_change_extra.json) · [Stationary fit](density_stationary_extra.json) · [Exposure-only control](exposure_extra.json)

**A major caveat.** The high discrimination was largely an artifact of the particular movement stream. The local body inputs almost perfectly identify the noisy instrument in this simulator. The image-only input has little discrimination. Repairing just the lateral component of the unreliable sensor reduced the average indicator from 1.89 to about 0.0001. The numerical scale is arbitrary. On patch-dependent scale changes without the usual random jitter the same rule gained only 1.94 points versus 7.71 for the history read. Pure angle drift is another weak point. A good uncertainty score can fit the wrong physical cause. [Faults](faults.json) · [Recognition](precision_dev.json)

Dynamic weighting of heading cues has a biological precedent in [Fetsch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3398428/). The animals received conflicting visual and vestibular cues of variable reliability. Input-dependent noise estimates are a known approach in [computer vision](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html). Neither establishes our scalar estimator, the corruption law, or an interval prefix sum as the brain's mechanism.

## 6. How much fits at once?

In the same 242 moments on 54 walks with at least eight eligible overlapping old cameras, the direct readout had 46, 65, 102 and 183 cm average error for one, two, four and eight old cameras when simultaneous cues were simply added. Accounting for overlap gave 47, 46, 47 and 47 cm. The interpretation retaining the original file needed 32 cm with eight. Only one moment supplied 16 valid earlier cameras. I would not give a 16-camera estimate on that evidence.

This is a favorable, simultaneous, eight-step memory task with known cues, measured ranges and orientation, and intentionally disturbed translations. At 64 steps, the eight-camera direct error rose to 142 cm. The readout had been trained at delays four and eight. The failure is a warning against relying on it as a durable replacement for evidence. It is not a proven limit of a retrained system. [Capacity protocol](CAPACITY.md) · [Numbers](capacity.json)

## 7. Change the axes without changing a walk

A belief used by different consumers needs a stable reference. I changed the orientation and origin used to express the same signed comparison. I also advanced all timestamps by 2,867 while preserving the time between events. I tested all 9,944 eligible DEV questions under poor odometry with estimated range and the comparison-history calibration.

The interpretation projected into the actual matrix changed 68 and 22 pass/fail judgments across the two fits after reorientation, and 118 and 24 after the shift of the clock. Mean changes of position were 1.04 and 0.53 cm for the rotation test. Under the separate 48-number state **none** changed in either test. Removing the original mixer's ongoing input to the projection also eliminated the flips. Peak drift in the separate state was about a micrometer across the tested axes. These are effects on a fixed gauge stress test, not every possible transformation of raw video. [Test](REFERENCE.md) · [Results](reference.json)

The recurrent carrier is a superposition of ordinary activity and geometric writes. A coordinated change of basis on the geometric signals and queries does not automatically rotate the contribution of unrelated activity. An agent could canonicalize its starting orientation and time. Explicitly distinguishing the spatial component also makes its transformation law testable.

## 8. Change the instrument, including how it fails

Most of the movement perturbations in training initially changed sideways noise, forward noise, angular drift and a slip component together. A small recognition network could identify a sensor by the wrong clue. On the original panel, independently varying these faults during training helped on unseen fault types. I froze the same comparison for two additional probe shards, 48 walks with 4,754 eligible old rays.

| Change in correct placement against original filing, percentage points | History calibration | First interval likelihood | Separately varied faults |
|---|---:|---:|---:|
| Accurate instrument | −0.45 | −0.01 | −1.20 |
| Poor, original motion law | +4.02 | +4.08 | +4.11 |
| Angular jitter alone | +3.94 | +0.15 | +4.39 |
| Slip per patch without random jitter | +5.01 | +1.88 | +5.42 |
| Smooth slip | +8.88 | +2.42 | +8.39 |
| Constant error in distance scale | −0.28 | −0.04 | −1.19 |

The gain after exposing faults separately comes at a price. On the original recovery walks, the improved transfer fit now costs 6.25 points on already healthy later-only reports. On the 48 extra recovery walks, it costs 3.78 [1.76, 6.14], while benefiting earlier reports by 5.98 points. The first interval likelihood had a 0.03 point gain after recovery on the latter walks. One fit tends to call a healthy instrument faulty. Another ignores actual smooth slip. A successful test on the paired synthetic noise law is insufficient for a rover. [Protocol](FACTORS.md) · [First panel](component_faults.json) · [Replication](future_faults.json) · [Recovery comparison](component_extra.json)

## 9. Did later evidence actually bear on earlier mistakes?

A measurement connecting two dates matters for a different pair when their relative errors are correlated. Under an independent-increment model for displacement, the covariance of two relative errors is the sum of the variances of the steps shared by the two intervals, with a sign determined by direction. This motivates a judge-only check. Actual errors can also share rotation and scale.

On 988 switch questions, 74.95% [63.40, 86.58] had at least one later comparison of overlapping surfaces that spanned at least half the measured route distance between the two filing dates. This excludes comparison images that showed either object. It uses the same proposed cameras. A matching surface required at least five close ray endpoints on both sides. A long shared interval can still be uninformative on a flat wall or a repeated corridor.

**Give a diagnostic the correct correspondence and signed displacement at those comparisons.** With known recovery time, reliable motion after it and linear interpolation along measured distance, the error in separation of the earlier cameras fell by 47.8 cm [21.5, 74.0]. Error relative to the centers of the two hidden objects fell by 40.8 cm [10.0, 67.6] from the original files. Keeping just one reading per object pair and walk, 130 questions, the reduction was 29.0 cm [11.9, 48.6]. This calculation had privileged information unavailable to the learner. It establishes that there were useful later constraints, even without opening target views. It does not mean that the learned matcher can recover those constraints, or that the earlier model missed 40.8 cm solely because of its writing rule. [Protocol](CREDIT.md) · [Census](bridges.json)

**Change only what the comparison says.** Keep that same favorable selection and interpolation, but supply the actual learned visual displacement. On the 988 readings, the 40.8 cm gain becomes −0.25 cm [−11.17, +11.03]. Supplying measured ranges instead gives +0.62 cm [−10.30, +12.03]. With only the *direction* supplied by the references and length from the learned comparison, +5.60 cm [−2.80, +15.23]. With the true length but estimated direction, the result is noisier and negative. Restricting to one question per pair gives +6.32 cm [0.72, 11.65] with the learned displacement versus +29.03 cm with the true one. No pair in this test could be shown again.

The comparison was fitted in a controlled local alignment problem with many sub-meter errors. A later view can be several meters away from where the instrument predicts. The result puts the accuracy of the *signed alignment* on the critical path for this form of inference. The gap can also involve the interpolation's use of uncertain evidence. Knowing which views overlap and having a useful distribution over their relative positions are different achievements. [Controlled substitutions](vector_information.py) · [Results](vector_information.json)

## 10. Check every recurrent coefficient

A projection could hide a very small but decisive trace. I extracted all 98,304 coefficients in the six recurrent matrices at the eligible moments. The smaller reader now had to learn just one distinction, the association of two identities with two directions. No gradient entered the agent. The diagnostic supplied the two target bearings for scoring only. The probe has a learned low-rank read of both axes and a nonlinear decoder. It still represents a restricted family of questions.

At checkpoint 2, the held-out assignment accuracy across the original trajectories was 50.33% [48.68, 51.90]. On the 404 strict swap cases, balancing the two versions, the learned matrix reader gave 50.06% [49.69, 50.58]. The sign of the answer stayed the same in 803 of 808 case-by-fit comparisons. Withholding the external recalls changed how much the internal state moved, so an intervention was reaching the recurrent computation. Its median relative size on the full matrices was 0.129% with retrieval, 0.066% without.

The matrix reader memorized the *diagnostic training set*. Its final training loss reached about 0.037 while its selection loss deteriorated to 1.65–1.67. Both selected readers stop after one epoch. This is direct evidence of limited generalization by the probe. I would not infer an information bound from it. The same test on the public output also gave 50.06%. [Precommitment](COMPLETE_STATE.md) · [Extraction](all_state.py) · [Training](matrix_read.py) · [20% results](full_state2.json) · [Independent recount](audit_state2.json)

**At checkpoint 5** the median relative size of the intervention in the matrix increased to 0.372%, compared with 0.085% when all archive retrievals were denied. Strict assignment was 50.00% [49.74, 50.28]. The readers made 800 unchanged assignments across the 808 trials, four useful reversals and four reversals in the wrong direction. At each age the 808 measurements are the two fits on the same 404 cases, with intervals computed over 24 mazes. The public state gave 49.94%. Both matrix fits again stopped at the first selection check. [50% scores](full_state5.json) · [Independent recount](audit_state5.json)

**Give a diagnostic the difference between the two histories.** An assignment-related change could be too small to stand out in this setting. With access to both histories, the experimenter can subtract out unrelated activity. Fit a regularized linear readout of the difference against the two possible assignments to the named directions. Give each maze equal weight, and always keep its observations together. This is impossible for the deployed agent in a single maze. A perfect association would still not establish that a single history could be queried.

Leaving out one maze at a time, the privileged matrix decoder scored 48.46% at 20% and 65.60% at 50%. The latter had 18 of 24 walks above half and a one-sided probability of 0.0057 under grouped sign reversal. Pooling repeated cases by count gives 60.40%. Under separate presentation of each history, exactly that same fitted linear decoder gave only 50.87%. Its positive control on the supervised recognition and location results gave 100% paired and 99.89% individually. This motivated a separate test on new color interventions with the 50% readout fixed. [Prediction made before this test](HINT.md) · [Readout](hint.py) · [All controls](hint.json) · [Replication protocol](HINT_REPEAT.md)

**The 65.60% observation failed replication.** I froze the decoder using all 24 DEV walks, then rerendered 86 possible swaps from 288 additional walks. The same strict conditions produced 1,381 questions from 83 mazes, 82 of them large. I asked the same question without a single new fit.

| Source of the counterfactual difference | Equal weight per walk | Pool by question | One history at a time, by walk |
|---|---:|---:|---:|
| Checkpoint 5, all six matrices | 51.09% [45.96, 56.30] | 49.89% | 50.01% |
| Same, before rounding for disk | 50.91% [45.77, 56.16] | 49.82% | 50.01% |
| Same, public output | 47.96% [43.04, 52.85] | 48.73% | 49.91% |
| Same, denied all external recollections | 48.28% [43.12, 53.43] | 50.25% | 49.81% |
| Checkpoint 2, all six matrices | 53.83% [48.84, 58.88] | 52.93% | 50.02% |

For the primary contrast, 36 of 83 walks were above half, grouped sign-flip probability 0.3448. Giving the query in the initial camera's axes instead gave 51.85%. In the 815 cases with a substantial change in bearing during the same hidden interval, reading the current response improved on holding the earlier one by 3.4 points [−2.1, 9.3]. No direction is established.

I also crossed all three sources of a different state at the last memory refresh. Identical inputs reproduced both intact states exactly. Giving only the changed entering Mamba state, keeping subsequent percept inputs and the offered archive identical, gave 52.07%. Changing only the offered archive gave 53.01%. Changing only the current tokens, which can still contain earlier S4D context, gave 48.51%. All three intervals cross 50%. Every path moves the activations. A pathway carrying a useful *answer* was not established. The earlier significance may reflect the variability of a 24-maze panel, many related investigations or a real effect which failed to generalize. I withdraw it as evidence for a usable geometric identity code.

[Scenario list](hint_cases.json) · [Exact decoder conversion](hint_identity.json) · [Replays and crossovers](trace_swap.py) · [Verification](trace_sanity.json) · [Scorer](trace_score.py) · [All results](trace_repeat.json)

## 11. Updating a relationship and tracking how well it is known

I compared two independent changes under the recorded-motion teacher. One changes which displacements get scored, at fixed information. Of the 12 queries per update we can score six old-to-current and six old-to-old by taking differences of labels we already have. The second change keeps a covariance of the 24 cue dimensions, shared across the two translation axes. A given disagreement can count less if the same relation is already well constrained. The control resets this covariance to identity before every pair of support views while preserving the estimated relationship. Both use exactly the same learned precision and gain parameterization, two starts, 600 updates, clean and degraded movement, and both types of range. The earlier two-date delta is also retained.

The full update gives an online form of regularized least squares at fixed cues. I checked every prefix of a synthetic problem against direct solutions. Maximum difference 3.11 × 10⁻¹⁵ in the mean. The batched training path and sequential computation differed by less than 0.000002 on the training check. The fitted numbers need not be calibrated physical covariances, especially on a route that repeats the same views. [Protocol and literature](CREDIT.md) · [Update](spatial_update.py) · [Controlled check](update_check.json) · [Fits](spatial_fit.json)

| Estimated range, poor motion | Eligible questions | Improvement after both disappeared, cm | Final advantage over reset uncertainty, cm | Final advantage over the earlier delta, cm |
|---|---:|---:|---:|---:|
| DEV | 9,397 | 3.78 [1.13, 6.89] | 2.32 [1.08, 3.58] | 0.14 [−2.06, 2.40] |
| Earlier other walks | 8,872 | 0.71 [−1.13, 2.64] | 2.43 [0.83, 4.17] | 2.11 [−0.36, 4.64] |
| 48 further walks, 45 contributing | 5,004 | 2.00 [−0.56, 4.53] | 3.51 [0.07, 6.62] | 0.70 [−3.43, 4.32] |

The carry plus contrast fit is the predeclared candidate. Both starts improved after disappearance on the last set, but the interval is still wide. Only one question per pair and gap gives 0.42 [−1.27, 1.86] cm there. When no later selected view showed either item, the effect was 1.71 [−2.40, 5.42] cm on 1,779 questions. With more reliable later movement in the separate 988 switch cases the change from the pre-recovery estimate was 1.39 [−4.73, 6.90] cm. Its sign alone is too little to conclude that distant evidence reliably updates a hidden relationship.

**Carrying uncertainty helped its own matched comparison** in each stationary panel. It is not a clear win over the earlier update. The contrast teaching adds only 0.42 [−0.74, 1.26] cm versus the same covariance trained on displacements to self on the last panel. There is no demonstrated reason for a special objective for old relationships. The covariance uses 576 more scalars and has a numerical cost. Similarly, its uncalibrated placement improves the older raw two-date reader from 21.0% to 22.6% on impaired DEV motion while costing about one point when accurate. Neither variant is in the end-to-end forecast run. [DEV](spatial_dev.json) · [Transfer](spatial_transfer.json) · [Sensor recovery](spatial_switch.json) · [Reserved probes](spatial_fresh.json)

## 12. Can the archive omit the addresses completely?

For this stricter version the active state must answer even where to seek a useful comparison. Only old local imagery, ranges and dates are available on the evidence side. The remembered camera position **and facing** must come from a matrix of current activity. The current integrated motion is given. The date basis is either fixed cosines or learned from 240 training walks by principal components. Both code the camera using four numbers per basis component. A shared time table and deterministic cumulative sums are outside the active state. [Mathematics](FORWARD.md) · [Design](ACTIVE.md) · [Implementation](active.py)

| 96 DEV walks, before any visual update | Active trajectory scalars | Error vs the original center, poor motion | Facing error | Old ray placed correctly, poor motion | Placed correctly, clean motion |
|---|---:|---:|---:|---:|---:|
| Cosines, 12 | 48 | 4.05 m | 60.7° | 2.07% | 2.21% |
| Cosines, 64 | 256 | 0.52 m | 19.7° | 11.15% | 19.15% |
| Cosines, 128 | 512 | 0.185 m | 9.33° | 14.65% | 36.13% |
| Cosines, 256 | 1,024 | 0.062 m | 4.58° | 16.35% | 52.97% |
| Fitted, 256 | 1,024 | 0.094 m | 5.07° | 16.53% | 50.65% |
| Cosines, 512 | 2,048 | 0.019 m | 2.36° | 17.72% | 63.75% |
| Full rank | 4,004 | <0.001 m | <0.001° | 17.81% | 71.67% |
| Access the original estimates | — | 0 | 0 | 17.81% | 71.67% |

These errors measure **loss in retaining what the instrument reported**, even where the instrument was wrong. The final two columns measure actual placement with image-estimated ranges. Full rank changes the representation and preserves the trajectory. It does not discover that the estimates are wrong.

**Disable all coordinate access including while looking for new evidence.** Use 1,024 scalars, fixed before scoring, plus the separate 48-number correction and its calibration. With cosines, the correct cell rate under poor movement rose from 16.35% to 19.74%. With the learned basis it rose from 16.53% to 19.18%. The same interpretation with the original coordinates available reached 21.78%. Only about 55% of the earlier cameras selected from the cosine state were the same ones selected from the original reports. On accurate movement the loss is much larger, 50.37% versus 71.45%. This is not a way to discard the measured path while preserving quality.

The pattern replicated on the other 96 walks and 9,831 rays. The cosine state reached 18.48% versus 20.46% with old addresses under poor motion, a 1.98 point loss [1.01, 2.99]. With accurate motion the figures are 50.86% and 71.10%, a 20.24 point loss [18.71, 21.80]. The full-rank control reproduced the placement rates. At full rank on DEV a tiny number of near-tied comparison dates differed in floating point. The test does not require bit-identical timestamps. [Coordinate tests](active_check.json) · [DEV](active_dev.json) · [Additional walks](active_extra.json)

This is a genuine direct linear read of an evolving state, including a learned comparison component. The trajectory code is an explicit inductive bias in a capability experiment, separate from Mamba's preexisting matrices. It encodes a *path*. The probe knows which date to ask for the graded item, and there is no evidence of independent understanding of the maze's connectivity from this score. A basis of 256 by 1,001 is also 256,256 shared entries if tabulated. The active size alone omits this cost and the retained sensory archive.

**What went missing?** I restored either the old camera center or just its facing *at the final lookup*. With accurate movement, estimated range and the cosine state, placement on the extra panel was 53.10% unaided. Restoring facing gave 68.38%, versus 54.55% restoring position and 71.36% restoring both. On DEV restoring facing gave 69.20%, a 16.23 point gain [14.97, 17.42], versus 2.18 points [1.63, 2.77] restoring position. This is the cost of compression in this camera, and it was largely angular. [Post hoc test](which_axis.py) · [DEV](which_axis_dev.json) · [Transfer](which_axis_extra.json)

**A change at the same capacity.** The fixed-compression state used 512 scalars for translation and 512 for two circular components. I replaced the latter with the same 512 scalars for accumulated reported turn. The final read converts that scalar angle to a direction. This is a comparison for an upright planar camera. Under the same budget mean facing error relative to the measured trajectory fell from 4.58° to 2.50° on accurate DEV motion and from 4.56° to 2.35° on the additional walks. The check with only 256 terms for angle gave little of this gain.

| At exactly 1,024 active trajectory values, corrections on | Circular pair | Accumulated turn | Original file |
|---|---:|---:|---:|
| DEV, poor odometer | 19.74% | 21.21% | 21.78% |
| Additional, poor | 18.48% | 19.75% | 20.46% |
| DEV, accurate | 50.37% | 60.52% | 71.45% |
| Additional, accurate | 50.86% | 60.99% | 71.10% |

The improvement on the extra accurate walks was +10.12 points [8.95, 11.27]. The revised active representation still loses about ten points when it has good instruments. A simpler causal policy is to keep evidence of what the body reported, especially its orientation, and let the belief estimate how those reports should now be related. [Heading motivation and scope](HEADING.md) · [Read](heading.py) · [DEV](heading_dev.json) · [Additional walks](heading_extra.json)

## 13. Is the learned comparison just seeing the wrong examples?

The original 84-feature network learned alignment on selected pairs under artificial offsets. I also fitted the same network on the views selected during actual noisy walks. It gets the displacement target from the more reliable training instrument. Both new fits used the same number of inputs, optimization, stopping walks, seeds and supervision. One used exposures sampled from the original training distribution. The other used the pairs the learner would actually encounter. This is a comparison of the two packages of examples. We did not tune the temporal interpretation to the new signed vectors.

**Better local estimates did not suffice.** On the 96 additional walks under poor movement, error on the proposed support pairs fell from 1.144 m to 1.091 m with the change in experience. Placement fell from 20.30% to 20.12%, a difference of −0.18 points [−1.04, +0.66]. Substituting another walk's proposed changes dropped it to 13.85%. On the better instrument the new fit lost 1.61 points [0.84, 2.41]. On accurate movement, −0.12 points [−0.56, +0.31].

Even with the diagnostic overlap condition, the switch test of later evidence was uncertain. The new comparison gained 6.31 cm [−11.19, 23.80] over filing on all questions, 11.23 cm [2.21, 20.26] on one question per pair, under the favorable interpolation diagnostic. Without overlap information the latter was +0.38 cm [−6.93, 7.76]. Improving the local comparison is useful to investigate, but choosing the better isolated fit would have been a poor way to choose a belief update.

[Protocol](VECTOR.md) · [Fit histories](vector_fit.json) · [DEV](vector_dev.json) · [Transfer](vector_extra.json) · [Later evidence](vector_switch.json)

## 14. An opening that can only be distinguished by earlier evidence

Swapping colors leaves the maze unchanged. I also changed the layout. In private, software-rendered copies of the 96 DEV worlds I removed a **single intervening wall tile**. On the map, the shortest path between its two open neighbors went from a median of six **grid edges** to two in the admitted cases. These are graph distances. An actual action can rotate the camera or move it only part of a tile.

The two walks replayed the same commands and goals. Among 96 potential changes, 88 matched constraints through the entire requested prefix, 84 had a gap in all altered image and range samples, and **56** met the full replay, visibility and footprint checks. There were 30 small and 26 large mazes. All 56 had compatible recorded reward and physical paths, with maximum measured camera discrepancy below 2 × 10⁻¹⁵. The median exact gap was 134.5 images, range 66–471. Geometry edits can affect object visibility, the texture of a contiguous wall, or shadows. We required a direct effect through the changed tile. The exposure is seeing a different previously existing scene in each branch. The wall does not disappear halfway through the episode.

Give the 50% checkpoint its factual or changed history **only through the preceding step**. Preserve the incoming motion, command, current camera matrix, sensory cache of the last eight views and common uniform look tape. Withhold the target image and the target depths. Issue the first forecast as the altered region comes back into view, averaging four paired draws at zero target signal. The training check agreed with the usual first draw within 8 × 10⁻⁷. Swap only an unavailable input at the target as a negative control. Keep every valid pair. [Protocol](DOOR.md) · [Candidate selection](opening.py) · [Physical change](door_render.py) · [Checks](door_inventory.json) · [Model interventions](door_belief.py) · [Estimator](door_score.py)

**What actually changed the trained forecast?** On the 239 affected cells the forecast moved in the right direction in 51 of 56 paired worlds. Across all affected cells, the projection of the change in the prediction onto the actual change in the latent target was **0.517 [0.374, 0.627]**. One would mean matching the full change in that direction. This is not a percent correct. One large change contributed 18.8% of target energy. Omitting any one walk gave 0.473–0.543. The four noise draws gave 0.511–0.525. On a stricter test requiring both versions to be closer to their respective true targets, 31 of 56 passed.

| What was allowed to differ at the question | Response along the true change |
|---|---:|
| All of the earlier evidence | +51.67% |
| Only the spatial archive, same Mamba and S4D | +52.13% [38.09, 63.06] |
| No spatial reads, Mamba and S4D as observed | −0.58% [−1.00, −0.23] |
| No spatial reads, only Mamba different | Under 0.01% in magnitude |
| No spatial reads, only S4D different | −0.58% |
| Same prior, perturb unavailable target content and range | Exactly zero |

The earlier evidence changed the actual forecast primarily through the denoiser's spatial memory. That is stronger than retrieving an answer with a special-purpose classifier. It does not show that Mamba or the agent knows how to take a shortcut. In particular, the archive intervention includes its keys, notes, measurements and all the work already done by the two histories. [Source measurements](door_results.json)

![Which memory predicted the opening, with two raw sensor examples](passages.png)

**Why do two large changes behave so differently?** These two cases were chosen by the area of the real change, independently of the response. On the first, 92 earlier images were affected and 138 and 172 earlier altered patch centers could project to the affected returning cells in the respective versions. On the second, there were two earlier affected frames and no such projected center in either. Across all 239 cells, 209 had candidate coverage in both worlds. Their mean response along the true change was 57.22%, compared with 3.36% in the 18 cells covered on neither side. This is a post hoc physical association. I counted potential samples independently of the attention weights. Resolution, depth and the distance of the old view all matter. Global lighting affects the encoding even on patches that did not visibly change, so the figure reports only changed cells. [Coverage](barrier_coverage.json) · [Computation](barrier_coverage.py) · [Figure](barrier_plot.py)

**Is that just a consequence of exact geometry?** I reconstructed all 56 pairs with identical forecast results, then crossed two parts of the archive under one identical query. With every code and stored value held fixed, swapping their 3D surface locations and optical distances reproduced 26.05% [18.57, 32.05] of the target change, positive on 49/56. Restoring the original point addresses but changing the rest of the archive gave 30.65% [21.21, 40.98], positive on 51/56. Both gave 52.13%. The interaction was −4.58 points [−12.15, +1.72]. Averaging the two orders of substitution attributes 23.76 points to the point addresses and 28.37 to the other contents, for this defined contrast.

Thus exact geometry is doing a substantial part of the work. A camera's local measurements and their interpretation also matter. Contents include earlier learned values built from RGB **and** depth. They are not an RGB-only control. Intervening independently can put the coordinates and the appearance into an impossible combination. These are causal tests of input dependence, not isolated estimates of what either branch would learn alone. [Registration](ADDRESS_OR_CONTENT.md) · [Program](door_geometry.py) · [Raw comparison](door_geometry.json)

## 15. Four times the duration

Twenty-four new 15 × 15 mazes, 4,000 actions each. These are walks by the physical data player. No trained navigation score is claimed. The small 48-scalar estimate and its calibration receive the same sensory comparisons as before, every eight steps, extrapolating its periods without resetting. The ten coefficients were fixed beforehand. The 1,024-scalar direct compression, which depends on episode length, is **not** used here.

There are 1,810 eligible earlier rays. I checked them with independent visibility and the original positions, where all 1,810 reprojected to the intended cell. The ranges below are estimated from RGB. No method was told whether the selected ray would return. Surface criteria and sampling differ from the earlier return-rich 96-walk panel, so their percentages are not directly interchangeable. [Sampling and a failed camera guard](LONG.md) · [Recording](long_collect.py) · [Scoring](long_read.py) · [Audit](audit_long.json) · [Results](long.json)

| Incoming motion | Filed estimate | Interpreted estimate | Gain, percentage points | Filed → interpreted for sources older than 1,000 steps |
|---|---:|---:|---:|---:|
| Poor | 9.06% | 11.49% | +2.43 [0.69, 4.10] | 2.23% → 4.65% |
| Better | 24.09% | 27.85% | +3.76 [1.77, 6.08] | 9.67% → 16.91% |
| Accurate | 66.80% | 66.49% | −0.30 [−0.90, +0.16] | 62.08% → 60.59% |

**Some benefit survives, absolute reliability does not.** For 269 eligible sources older than 1,000 steps, the gains were +2.42 [0.48, 5.23] and +7.25 [2.81, 12.87] points on poor and better movement. Only 34 dated earlier than 2,000 steps before the query. Here age is the selected source's age. We required the prior 64 views to be uninformative, not continuous invisibility since the old date. The last 1,000 steps, including shorter returns, gave +2.60 [−0.40, 6.05] points on poor movement.

Applying a four-times slower clock *without fitting it* helped more on the better sensor but less on the poorer one. Only three old questions in one walk had mean clock similarity over 0.35, too few to settle aliasing. Some dates around 2,900–3,000 steps apart have similar codes mathematically. The number of such useful encounters in this experiment is too low to blame the main failure on it.

## 16. Does an actual world know when to rely on a memory?

The independent projection tests measure whether a particular old sensor sample could land in the right camera cell. They do not determine what any actual forecast will do. I replayed every original DEV walk from the start on the closed 20% AP1.6, with the same uniform look tape, the same commands, the same 1,001 observed frames, all three Mamba recalls, the ordinary record, denoiser and spatial notes. The world received measured depth as it did in training. The CPU path first had to reproduce the untouched calculation. These are teacher-forced histories, followed by one-step forecasts. This is not an autonomous dream, a navigation task or a localization fine-tune.

I fixed eight real frames per walk richest in genuinely long-unseen areas by the independent judge, before computing the experimental scores. The primary error is mean squared error per latent element on those returning patches, averaged over the eight corruption levels. The zero-signal condition with no current target content is reported separately. The color reading is an auxiliary decoder fit on the monitor set using the same real lighting in every arm. It is a measurement of the coarse prediction, not the world's autonomous light output. “All cells” below includes ordinary and recent areas of these frames. These frames are deliberately enriched, not a random sample of play. The expensive comparison uses one fixed fit (120). Intervals resample complete paired walks.

[Plan](WORLD.md) · [Calibration and small-state control](WORLD_EXTRA.md) · [Withholding the read](ABLATION.md) · [Full replay](world.py) · [Reference comparisons](segments.json) · [Causal and small-state tests](extra_check.json)

### What the position change buys at 20% training

On 96 mazes and 6,928 long-return patches, integrating poor wheel-like measurements without checking old views cost 354.6% additional latent error. Letting the active interpretation revise where each observation belongs lowered that error 20.38% [15.12, 25.48] against this impaired baseline. A shared translation lowered it 15.03%. Letting different old observations move differently saved another 6.29% [2.19, 10.33] relative to the shared translation. With no target signal, latent error fell 21.29% [15.71, 26.71] against impaired filing. The color readout under the same condition improved by 21.99% [15.38, 28.33].

This recovers **26.1% [19.6, 32.3] of the extra latent error** introduced by motion noise. It cost 1.82% [0.59, 3.15] error on precise motion. The smaller mazes benefited more under poor motion, 26.71% versus 13.43% in the large ones. The extra benefit over a single translation was unresolved in the large half. [Five-arm results](forecasts.json)

The extended controls covered all 96. Each row below uses the same 6,928 returning patches and the same original 20% world.

| Use of spatial observations | Poor motion, error ↓ | Accurate motion, error ↓ |
|---|---:|---:|
| As filed | 0.08038 | 0.01768 |
| One shared position change | 0.06829 | — |
| Per-date change, Mamba matrix | 0.06400 | 0.01800 |
| Also calibrate the size of that change | 0.06403 | 0.01768 |
| Same calibration, separate spatial state | 0.06401 | — |
| Withhold the denoiser's spatial read | **0.03967** | 0.03979 |

Putting the calibrated estimate in the small separate state rather than the existing matrix changed the error −0.02% [−1.26, +1.22]. This interval shows similar performance at these settings. It is not an equivalence proof. Correcting the magnitude of the spatial change reduced the clean-motion cost to +0.005% [−0.135, +0.143]. The forecast and reactive reward losses barely moved over 96,000 steps including 843 paid steps. The direction is unresolved. Ordinary gaze and commands were controlled here so no policy could exploit a newly recognized place.

**The more important control reverses the conclusion.** Under poor motion, adjusting old locations still caused 61.39% [48.92, 74.91] more return error than withholding that content. It beat withholding on just 13 walks. Under accurate motion the archive helped all 96 and denying it increased error by 125.06%. In the descriptive subset where the selected earlier sample newly reached the right cell, adjustments reduced the latent error by 42.4% against filing on 605 cases. This does not establish that it was chosen by attention. It is also not the main test, which includes the many cells whose assignments remain wrong.

[Ten-arm scores](all_worlds.json) · [Independent selection and recount](audit_full.json)

### Where to put the observation and whether to use it

On the first 24 walks, changing the estimated geometry helped against poor raw addresses but was worse than withholding the spatial read. This was the reason for an extra experiment. The withheld condition disables all spatial evidence in the denoiser throughout that history. Mamba's general moment retrievals, sensory record and short temporal attention remain available. I verified that changing the stored denoiser values then had no effect.

I transferred the previously fitted **predicted uncertainty in relative motion** to a question about the camera. How likely is a perturbation small enough to preserve the spatial detail of this sighting? A distant surface takes a larger error to shift by half a cell than a near one. I used the fitted two-dimensional error distribution and an inscribed disk at the projected depth to estimate reliability. The denoiser still asks its original questions. The uncertain fraction of each answer contributes zero, including to the statistics of the match. The weight not admitted remains in the denominator. Removing an answer is different from redistributing its influence among the other alternatives.

This is a **hand-derived transfer of a learned measurement**, not a probability learned directly by the world. The fit used controlled displacement corruption and reference motion. It extrapolates from long to short gaps, uses a scalar motion scale, treats every point as if projected at the center of its assigned cell, and does not model visibility, heading or range uncertainty separately. It is vulnerable to the sensor confound in §8. A forward test with the weights forced to one recovered every original score, file and belief exactly. Zero matched declining completely. Changing future evidence left preceding predictions unchanged. [Rule and decision](ADMISSION.md) · [Implementation](admission.py) · [Equivalence](admission_check.json)

### First 24 walks, diagnostic

For 1,595 returning cells with poor motion, the combined rule reduced latent error **10.86% [7.5, 14.2] versus declining**, 34.52% [24.3, 43.2] versus applying the calibrated coordinates alone, and 3.01% [1.3, 4.9] versus weighting the original positions. Latent error with no current signal fell 11.80% versus declining. Accurate-motion cost was under 0.1% in magnitude. These passed the predeclared condition for an unchanged replication in the other 72. Error still exceeded exact-odometry performance by 115%. [First panel](admission_first.json) · [Paired scorer](admission_score.py)

### Replication on the other 72 walks

The choice and parameters were frozen before this comparison. The 72 walks include 5,333 returning patches. They had been used in other diagnostics. These are independent walks from the first 24 for this intervention, not a new FINAL evaluation.

| Change in latent error, relative to withholding spatial recall | Long returns | Recently visible patches | All patches on these frames |
|---|---:|---:|---:|
| Weight the original addresses by reliability | −5.21% [−6.86, −3.58] | −0.93% [−1.55, −0.31] | −2.15% [−3.41, −0.81] |
| Also reinterpret the addresses | −6.33% [−7.94, −4.66] | +1.30% [+0.02, +2.90] | +1.32% [−2.01, +5.67] |

**Selectivity replicated. An advantage for moving locations is conditional.** Against applying the coordinate change alone, combining it with reliability weighting reduced return error by 45.20% [40.34, 49.95], improving 72 of 72 walks. The combination beat declining on 58 of 72. The estimated gain changed from 6.33% to 6.39% with equal weight per walk and stayed between 6.06% and 6.61% in the leave-one-out check. For small and large mazes it was 7.96% and 4.69%. On accurate movement the difference from the ordinary uncorrected world was −0.23% [−0.87, +0.16]. Even with the intervention, poor-motion error on long returns was still 105% above accurate-motion error.

Adding the coordinate change to weighting alone moved the primary return error −1.18% [−2.38, +0.27]. With no signal from the current image, the same contrast gave −2.01% [−3.46, −0.48] on latent error and −1.98% [−3.41, −0.44] on the color readout. But over all cells adding the displacement to weighting cost 3.55% [0.54, 7.42] on the primary error. The simpler confidence-only option is a serious competitor, especially where the recent view is sufficient.

[All 72 walks](admission_other.json) · [Independent first-panel audit](admission_audit_first.json) · [Replication audit](admission_audit_other.json) · [Recount code](check_admission.py)

## 17. Change the answer while keeping the entire episode identical

The experiment above never edited old measurements. But a denoiser that takes different advice *during* the episode can write different learned notes when a view is first observed. I removed this explanation on the original 24 walks by storing the unmodified, poorly situated episode once. The coordinates used at a question and the trust assigned to each source can then change. No changes to Mamba's ordinary output, reward forecasts, S4D or stored state are allowed. I checked each memory array byte for byte after every read and reproduced the original and no-spatial-read controls exactly.

| At the question, identical earlier episode | Latent error on returns ↓ | Change vs no spatial read ↓ |
|---|---:|---:|
| Trust positions as filed | 0.08174 | +73.2% |
| Withhold spatial content | 0.04718 | reference |
| Only adjust the positions | 0.06424 | +36.1% |
| Only weight the original reports by reliability | 0.04336 | −8.1% |
| Adjust positions and weight each report | **0.04208** | **−10.8%** |
| Adjust, but give each source the mean weight of the entire query view | 0.05557 | +17.8% |
| Adjust, but share the mean within every pair of cameras | 0.04478 | −5.1% |

The combined read-only change saved **10.82% [7.40, 14.44]** versus declining and 48.52% [42.55, 54.38] versus the original poor read. Corrected locations added 2.96% [1.33, 4.81] over reliability weighting alone. With the normal history intervention also enabled, latent return error moved by only another −0.039% [−0.087, +0.006]. The benefit can occur entirely at the time of asking.

Using one mean weight for the whole query preserved total pre-attention weight but lost the advantage. It matters which evidence gets through. Against sharing weight by camera pair the advantage was unresolved on returns (−6.0% [−12.8, +1.7]) and clear over all the sampled cells (−32.6% [−38.4, −26.5]). The small and large maze subsets even favor different methods on the return-only comparison. The result supports selectivity and leaves open the best resolution. [Conditions](SAME_RECORDS.md) · [Frozen history](same_records.py) · [Values](same_results.json)

## 18. Terminal transfer

The separate training service for AP1.6 finished successfully on December 28, 01:15:42.924 to 12:47:37.909 UTC. That is **11 h 31 min 55 s** with zero restarts, including training, monitoring and releases. This is the run without learned localization. It does not cover the cost of the experiments here, an additional fine-tune, assessment after training or AW1.6. Training reached 25,600,000 frames and 15,625 updates. Final G1 on 2,000 monitor windows was 0.00180452. [Log extraction, including eye release](run_reference.json) · [World log](../../saccade_ap16_maze/p1_world1/log.jsonl)

The first published eye was v5396 at 90%, used at 80% for the remainder of world training. The terminal checkpoint served v6021, evaluated here at its actual 100% inference setting with the ordinary first-frame exception. This means the **distribution** for the eye is learned. It still samples. Passing the release guard is not proof of superiority. The final visual and reward intervals against uniform both include zero.

[The predeclared test](TERMINAL.md) uses a stricter timing than the preceding ones. One ordinary live history for each sensor. At the moment of each question the denoiser sees its real temporal cache, the preceding command, the existing record and prior belief, and the incoming motion. It has not received the current image, new goal or reward. The spatial interpretation and uncertainty use actual observations only through the preceding frame. Temporarily changing the answer cannot change which image or action comes next. Then the real agent looks and updates its history once, with the **ordinary** reader. The historical representations and gaze trajectory are the same within a sensor. The eye can follow a different history if the input motion differs. This comparison has no motor or controller fitting. [Source](terminal.py) · [Complete checkpoint reader](terminal_final.py) · [Staged step and causal checks](terminal_check.json) · [Cost trial](terminal_cost.json)

### A single question on the fully trained world

Twenty-four walks from the 72-walk replication, 192 selected frames and **1,910** genuine long returns. Each sensor condition includes 22,281 ordinary steps through the last question of each walk. The same real images, body path, recorded decisions, controller and random seeds were used throughout. The published eye chose a different window than a uniform draw with the same random number at 80.4% of steps. It chose differently from the clean-motion version at only four steps with poor motion and three with better motion. This is a comparison of matched recordings, not an assessment of the value of the eye.

These are **simulated** instruments. In both conditions the code redraws the error in scale every 20 meters traveled, adds independent translational error to each step and diffuses the heading with distance. The better instrument uses 2% standard deviation for each of the first two effects and 1° root mean square heading noise over 100 m. The poor instrument uses 5%, 5% and 5°. Both are extrapolations from a planar simulator. [Actual noise definition](../20261227_spatial_belief/drift.py)

| Error on returning cells, no current signal ↓ | As filed | Decline | Change location | Weight only | Change and weight |
|---|---:|---:|---:|---:|---:|
| Poor | 0.17407 | 0.06558 | 0.12957 | 0.06267 | **0.06210** |
| Better | 0.09692 | 0.05726 | 0.05180 | 0.04734 | **0.03805** |
| Accurate | 0.01506 | 0.05449 | 0.01506 | 0.01505 | 0.01505 |

- **Better motion.** The combination reduced error 33.54% [25.67, 41.66] versus declining. It helped in 23 of 24 mazes. The gain was 60.74% [48.77, 70.31] versus the unmodified read, and 19.61% [10.68, 29.99] versus weighting alone. The latter contrast matters most for distinguishing geometry from distrust. The gain over declining held in both maze sizes and was 14.97% [3.44, 24.56] over all 15,552 patches of the selected frames.
- **Poor motion.** The combination saved 5.31% [0.80, 9.13] versus declining, helping in 18 of 24 mazes. The extra gain over weighting alone was 0.92% [−2.73, 4.23]. There was no clear benefit across all cells. On that broader measure the estimated change versus declining was +3.94% [−4.56, +18.55] in error. Under this instrument the distribution over *what to rely on* matters most.
- **Accurate motion.** Compared with ordinary filing the change was −0.12% [−0.38, +0.22] in error. This is a favorable guard in the artificial sensor family. It is not an assurance under unfamiliar faults.

The extra benefit of reinterpreting locations over just weighting the stored evidence was 18.69 percentage points larger with better motion than with poor motion [10.52, 28.63], resampling the *same* mazes across both sensors. Even 0.03805 is still much higher than 0.01506. The stronger results on better sensing do not erase the remaining performance gap. This readout **transfers**. The world, eye, histories, exact timing and corruption levels differ from the early test. This is not evidence that the published eye produced the gain or that Mamba spontaneously learned a map. [Terminal scores](terminal_results.json) · [Reduction](terminal_score.py) · [Independent recount](terminal_audit.py)

## 19. A consistency error in the location read

A belief about the displacement between two dates should give zero for a date paired with itself. The first version was taught to estimate only relationships to earlier observations at least 65 steps away. A spatial reader can ask about any view from five steps back. I checked the implied displacement to **every eligible camera**, independent of visibility, in the 768 forecast moments. With poor movement the single-date interpretation proposed correcting the camera against itself by **22.56 cm [20.84, 24.36]** on average. The camera never literally asks for that impossible lookup. It exposes the behavior of the learned function next to the short paths on which it is used.

| Age of the reported camera | Error of the measurement | Single-date interpretation | Two-date estimate |
|---|---:|---:|---:|
| Same instant | 0 | 22.56 cm | 0 |
| 5–16 steps | 14.86 cm | 28.76 cm | 15.23 cm |
| 17–64 | 43.44 cm | 49.68 cm | 44.10 cm |
| 65–256 | 98.98 cm | 84.43 cm | 86.00 cm |
| Over 256 | 188.22 cm | 148.11 cm | 133.02 cm |

The two-date estimate changes the write and temporal basis as well as the readout and uses a persistent state. Its error at 5–16 was still 0.37 cm [0.19, 0.56] worse than leaving the original relative movement alone. On the 5,921 eligible returning rays in this subset, with measured range, the two-date estimate placed 17.88% correctly versus 19.03% for the single-date estimate and 14.61% as filed. The direct difference between the two estimates was −1.16 points [−3.03, +0.68]. A more consistent displacement is therefore not by itself a demonstration of better forecasting. [Scope](LOCAL.md) · [Checks](local.py) · [Numbers](local.json) · [Subsequent test](RELATIVE_READ.md)

### What that changed in the live final world

I retained the ordinary history exactly and changed just the answer using [two alternatives](RELATIVE_READ.md). Both receive the same reliability mechanism. The first subtracts the current date's own estimated adjustment from every answer. It does not fit another parameter. The second is the earlier two-date state with the learned linked update and no decay. It changes the dynamics as well as the question. None of the earlier snapshots or pretraining results depended on the outcome.

In the 24 terminal walks the original and the repeated computations matched both the recorded gaze sequences and the common forecasts exactly. For each of 22,281 times per sensor the look was identical in the two passes. The unit of uncertainty is still a walk, not a look. [Recomputed answers](relative.py) · [Scorer](relative_score.py) · [All 24](relative_results.json) · [Independent recount](terminal_audit.json)

| Change in error from the original reliability-weighted single-date adjustment | Severe, recently visible | Severe, long returns | Milder, recently visible | Milder, long returns |
|---|---:|---:|---:|---:|
| Subtract today's own adjustment | −3.86% | −1.54% | +0.57% | +4.05% |
| Learn a two-date update | −4.15% | −1.75% | +2.51% | +3.66% |

**Keep the registered outcome inconclusive.** The two-date update improved 13 of 24 walks on the main recent-cell measure under severe drift. Its interval was −9.689% to **+0.0027%**, just crossing zero. The upper end on long returns was +1.385%, inside the 2% tolerance. Resampling the same 24 a million times instead of 8,000 moved the upper recent-cell endpoint to −0.0276%. That difference measures Monte Carlo sensitivity at a borderline decision. It cannot create new observations. [Precision check](precision_check.json)

The two-date interpretation still beat weighting alone by 2.65% [0.43, 5.02] on severe long returns and 16.67% [9.96, 24.59] on milder ones. A comparable result from subtracting the current correction makes the update itself harder to justify. The remaining walks are the [separate fixed confirmation](CONFIRM.md).

## 20. Did the better answer survive on other walks?

**Yes. Advance a relative spatial estimate with uncertainty to a fine-tune.** Evidence for the exact update rule is weaker. The distinction that matters is whether we ask how one observation relates to another, and how precise the answer has to be to predict a particular part of the view.

I used the 72 remaining DEV walks, 36 per maze size, completely separate from the 24 in §§18–19 for the terminal test. Earlier investigations had used these recordings. This is a replication of the intervention on the final checkpoint, not an untouched FINAL split. No refitting. The unit of resampling is a complete walk. All 100,000 draws pair the same observations and noise across treatments. The 95% intervals on other comparisons describe the pattern. They do not correct for all hypotheses considered in this investigation. [Prior decision](CONFIRM.md) · [Single-stream computation](confirmation.py) · [All results](confirmation_results.json) · [Scorer](confirmation_score.py)

The published eye and the unaltered agent processed 65,642 steps per instrument. Relative to the accurate-motion tape, the looks changed on only 24 steps under poor motion and 14 under better motion. Within each instrument they are identical for all arms. The score averages the squared error of four blind draws. Eight moments per walk were selected for many returns before any forecast. The [independent judge](../20261223_maze_judge/panel.py#L121) requires at least five of nine surface samples in one view 65 or more steps back with no sample in the last 64. That yields 5,018 long-return cells. There are also 23,541 recent cells seen well within eight steps. The 46,656 total include all cells on these selected frames. The findings concern one-step latent prediction.

### Primary result

On poor motion the linked update reduced **recent** error by **3.91% [1.54, 6.62]** relative to the original single-date correction. It won 47/72 walks. With walks given equal weight the gain was 3.89%. Omitting any one walk gave 3.18–4.20%. Both sizes improved, by 3.67% and 4.17%. On **long returns** the difference in error was **−1.28% [−2.92, +0.05]**, inside the upper tolerance of +2%. That passes both parts. It establishes preservation on long returns against the first correction. It does not establish superiority there.

### What was contributing?

The four rightmost columns all use the same method for estimating whether a report should influence the forecast. “Centered” subtracts the estimate for today from the first method's answer. “Linked” learns an update to a difference between two dates. Each uses the same incoming body path and historical data. Lower error is better.

| Mean latent error on long returns | As filed | Decline | Adjust only | Weight only | Single-date | Centered | Linked |
|---|---:|---:|---:|---:|---:|---:|---:|
| Poor motion | 0.16993 | 0.07450 | 0.13832 | 0.06940 | 0.06817 | 0.06750 | **0.06730** |
| Better motion | 0.09245 | 0.06662 | 0.05042 | 0.04552 | 0.04018 | 0.04030 | **0.03998** |
| Accurate motion | **0.01391** | 0.06389 | 0.01394 | 0.01394 | 0.01397 | 0.01397 | 0.01397 |

| Change in error on long returns | Poor motion | Better motion | Accurate motion |
|---|---:|---:|---:|
| Unchanged read vs declining | +128.10% [106.11, 152.01] | +38.77% [17.73, 62.79] | −78.22% [−80.68, −75.63] |
| Single-date with weighting vs declining | −8.49% [−10.69, −6.25] | −39.68% [−43.85, −35.23] | −78.14% [−80.60, −75.53] |
| Single-date with weighting vs unchanged | −59.88% [−63.69, −55.68] | −56.53% [−62.84, −49.00] | +0.37% [0.01, 0.91] |
| Single-date with weighting vs weighting alone | −1.77% [−3.25, −0.10] | −11.72% [−17.10, −5.91] | +0.20% [≈0, 0.67] |
| Linked vs declining | −9.66% [−11.72, −7.70] | −39.98% [−44.35, −35.19] | −78.13% [−80.59, −75.52] |
| **Linked vs weighting alone** | **−3.02% [−4.19, −1.95]** | **−12.15% [−16.35, −8.00]** | +0.27% [−0.01, 0.84] |
| Linked vs unchanged | −60.39% [−64.14, −56.27] | −56.75% [−63.07, −49.31] | **+0.44% [0.03, 1.09]** |
| Linked vs centered | −0.29% [−1.43, 1.11] | −0.79% [−3.47, 2.04] | +0.07% [−0.55, 0.75] |

- **Evidence about where it belongs adds value.** Comparing with the same weighting method isolates the usefulness of changing a location, including the effect on candidate membership and weights. The linked reader beat weighting alone on 52/72 walks with poor motion, and 55/72 with better motion. The difference in gains was 9.13 percentage points [5.02, 13.27] in favor of better motion. It beat declining on 67 and 70 walks respectively. Under poor motion, adjusting without protecting against unreliable reports was still 85.66% worse than declining.
- **We should respect relative geometry.** The centered control needs no additional fit. On recent cells it reduced error by 3.81% [1.65, 6.34] compared with the original when motion was poor. The linked update differed from centering by −0.10% [−0.83, +0.64] there and −3.03% [−4.75, −1.42] with better movement. A simpler read accounts for much of the gain. The evidence for insisting on the learned linked update is limited.
- **These comparisons matter outside the long-return mask.** Across all cells on these frames, single-date adjustment and weighting changed error by +1.72% [−2.89, +8.07] versus declining under poor motion, while centering reduced it by 4.72% [3.03, 6.39] and linking reduced it by 5.30% [3.66, 6.90]. With better motion the linked reduction was 18.64% [12.91, 23.93]. Against weighting alone it saved 3.08% [2.03, 4.25] and 13.99% [10.31, 17.60] across all selected cells.
- **Cost remains.** On accurate motion linking added 0.31% [0.02, 0.71] to all-cell error versus ordinary filing. Even with the better noisy instrument and linking, long-return error remained about 2.9 times ordinary accurate-camera error. Leave the exact-camera branch intact as the reference.

### Decision for Saccade

Keep the observation, including its local measurements. Maintain a compact, revisable estimate of the relationship between views **inside the agent's belief**. Let the visual reader and the eventual motor express different questions in that common frame. Pair this with uncertainty in the projection relative to the detail being requested. I would start with the simple centered interpretation as a control for a learned update. If the more general Mamba state contributes, it must demonstrate that against the small geometric state. In particular, spend capacity on correspondence and orientation before expanding the archive or adding a planner to a position head.

The current [lookup cannot train a new address from the image loss alone](FORWARD.md#how-a-belief-could-learn-to-do-this). Keep pose teaching on measured relative movement and investigate a continuous match between observed views for video. No matched result here says that video alone, joint training, self-generated history, an actor, or a different instrument would produce these scores. The unanswered question is whether **new** information can repair the **mutual** geometry of two unchanged hidden places. A return prediction can improve without that happening.

**Verification.** I recomputed every mean and the main contrasts and counts from the 216 raw files, checked the episode split, code, weights, role order, eye and source digests, and recovered 6,928 long returns across the two separate terminal panels. The two legacy implementations and the shared seven-arm runner agreed exactly on their control steps. On a real TRAIN sequence I changed the target view, ranges and subsequent measured movement. At all four tested updates the state available to the current question, the prefix used to estimate reliability and every displacement remained identical. The estimate at the next step moved materially on three of the four. The first update had negligible effect. [Timing check](causal_check.py) · [Values](causal_check.json) · [Recount](check_final.py) · [Coverage](check_final.json) · [Reproduction](REPRODUCE.md)

Three earlier CPU workers stopped unexpectedly. Their cause was not established. I resumed unfinished work and checked coverage before reporting. No accelerator jobs or training packages were changed.

## Cross-check of the separate AP1.6 readings

I checked Claude's original results at 4df04d6e against the saved forecasts. [The updated report at d9c1b9e1](../20261227_ap16_mazes/RESULTS.md) now includes the pooled denominator from this check. This comparison uses exact pose, measured depth, a fixed **uniform** fixation tape in [the standard judge](../20261225_grown_together/judge.py), the monitor-trained color readout and the average over corruption levels. It is distinct from the terminal intervention above, which uses the published eye, a genuine prior and latent error.

- The reported ratio **0.966** is for the **8,165** sites the judge labels “out of view.” The same judge keeps **3,184** more long-unseen sites whose best earlier view was at least 30° away as a different group. Over **all 11,349** long-return sites on the same 96 mazes, AP1.6's color error divided by its predecessor's is **0.9699 [0.9408, 0.9983]**. For the view drawn from zero target signal the ratio is **0.9805 [0.9369, 1.0242]**. Both pass the planned 1.05 tolerance. Only the first interval establishes a reduction. The recent ratio is 0.9573 [0.9516, 0.9632].
- Withholding the spatial read in that computation multiplied pooled long-return error by **3.85** [3.52, 4.18], compared to 4.36 for the similar-angle portion and 2.75 for other angles. In contrast, making all three of Mamba's ordinary queries return nothing changed the color-error ratio to 1.00029 [0.99959, 1.00106] on the 6,928 long-return cells selected for the rounds study. The latter still has the already-written archive for the denoiser. This tests the contribution of those readouts with that path intact.
- The combined reward comparison text in the original output directory records an order assertion failure. The two raw files use a different ordering of maze and step. The 96,000 unique pairs and reward labels agree exactly after sorting. AP1.6 minus the previous agent was −0.181 [−0.547, +0.153] thousandths of a nat. The recorded probability of reward 1 was 0.96587 on 841 first correct contacts and 0.00124 on 377 other first contacts. The original decision still holds. No one factor gets credit for the comparison of whole training runs.

[Independent calculation](reference_audit.py) · [All rows summarized with source digests](reference_audit.json)
