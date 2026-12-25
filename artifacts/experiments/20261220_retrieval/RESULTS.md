# Why retrieval fails in some consumers

20 December 2026. [Scope](PLAN.md) · [Locked tests](LOCK.md) · [Methods and research](METHODS.md)

**Verdict.** Distinct problems occur at cue formation, competition, transmission and use. The strongest shared result was in [the content-cued test](CONTENT.md). With unrelated initial cue representations, both interfaces failed at about 50%. With aligned initialization, adequate initial separation and an appropriate recipient, the eye reached 97.7–99.8% and the Mamba probe reached 95.8–96.6% at unchanged cue width. The exact questions were supplied. [Ordinary predictive learning](#what-transferred-without-the-recall-task) did not justify changing the eye or adding any recall objective.

[Scope](PLAN.md) · [Mechanics, papers and reproduction](METHODS.md) · [Explicit cue test](CONTENT.md) · [Spatial comparison](#what-the-successful-spatial-path-actually-does) · [Natural learning signal](#is-correct-earlier-evidence-receiving-a-learning-signal) · [Value projection](#what-survives-the-value-projection)

## Finding an old item

**The previous negative gaze result did not establish that direct retrieval is unnecessary.** It tested one way of transmitting the response. On the opposite side, a near-perfect answer to an explicit recall question cannot establish a need for that capability in AP1.

![Controlled retrieval and natural spatial prediction](retrieval.png)

The same 32 earlier transitions are available to the two diagnostic readers. We ask which side of the image was inspected at one of the transitions. The first observation of the oldest is 37 steps old. The newest is six steps old. At the point of selection the identity of the correct item is never supplied except in the marked positive control. Each fixed-delay fit always answers the same question. Model selection and natural prediction use no diagnostic-trained weights.

### The belief interface

Balanced accuracy by independent initialization on 3,308 older questions. Lower Mamba states are those of the real Phase 3 network. The supervised recipient is a small detector on the residual stream immediately after the read, before the upper mixers.

| Access at age 37 | Seed 9123 | 9124 | 9125 |
|---|---:|---:|---:|
| Original access | 62.1% | 62.6% | 62.1% |
| Normalize content comparisons | 63.2% | 64.6% | 62.6% |
| Add relative time | 64.5% | 80.8% | 97.8% |
| Relative time and normalization | **97.4%** | **98.2%** | **98.9%** |
| Same, rotate earlier values | 57.1% | 56.2% | 56.0% |
| Supply the right item and refit | 98.2% | 96.1% | 93.9% |

The ordinary softmax keys have no direct time coordinate. Permuting entries and their values together leaves the softmax answer unchanged. Temporal information can still be inferred from the sensory sequence. Ordered heads expose recency but impose a product of rejection probabilities on access to older items. At the newest eligible item the baseline already achieved 88.4–95.8%. In the interior, age 21, it got 60.9–62.3%, versus 95.9–98.3% with both changes. A useful query needs a way to select the relevant time and avoid having other similarities dominate.

On 1,986 identical histories with conflicting answers to different requests, the unmodified Mamba access mechanism answered **all** applicable requests correctly on 0–0.1% of histories. Adding time alone still failed there. With timing and normalization the three fits reached **99.8%, 94.4% and 97.6%**. Rotating the legal earlier values reduced that to 10.7–12.0%. No correct address was specified inside the attention weights. The test does give an explicit instruction for which delay to retrieve. The real system still has to form its own question.

### The eye interface

| Access at age 37 | Seed 9123 | 9124 | 9125 |
|---|---:|---:|---:|
| Original | 56.3% | 57.6% | 55.8% |
| Relative time | 56.7% | 56.9% | 55.9% |
| Time and normalization | 55.7% | 56.6% | 55.3% |
| Same with roughly 3× exposure | 55.8% | 57.8% | 54.9% |
| Same with value limited to the recorded fixation | 100% | 100% | 100% |
| Window modulation alone | 62.0% | 64.7% | 64.0% |
| Time and window modulation, full evidence | **99.8%** | **99.8%** | **99.8%** |
| Same, rotate earlier values | 56.4% | 57.0% | 56.5% |

The original branch adds one global response to a scene token shared across all windows. Let the window embedding be hᵢ, the scene s and response r. In the final two-layer head the hidden preactivation is A hᵢ + B(s + r). A common additive shift cancels between windows for a linear scoring function. The actual head has a nonlinearity, so the branch can work, but only differences in the nonlinear response give that shift a way to change the ranking. The alternative keeps s intact and changes each feature vector to hᵢ ⊙ (1 + r). It starts at the same identity. The same evidence can now directly change the relative importance of different features at each location. Removing the extra normalization still worked when this interaction and time were both present.

There is also a content problem. With time and normalization alone, keeping only two legal entries solved the task in one of three fits, and eight solved none. Removing content from the address score solved none. Keeping the original address and only the recorded fixation in the **value** solved it in all three. Balancing input groups by norm solved it in two. These are diagnostic isolations. Serving an eye that only remembers previous looks would discard much of what the agent needs.

Giving the additive head different time requests on the same scene made two of three fits nearly perfect. Equalizing total training examples on the fixed old question, even with a constant learned cue, did not reproduce that. The effect depends on the training problem, with pronounced seed sensitivity. [Per-seed answers, masses and controls](capability.json)

## What the successful spatial path actually does

I used the trained experimental place reader in the frozen Phase 3 system. Its inputs are local source states plus time, camera match, the observation's conditions and the recorded fixation. The learned spatial representation and registration step supply a list for **one requested place**. The evolving local hidden state makes a new request at four levels in the denoiser. The values are projected features of each observed cell at those levels. [Implementation](../20261218_request_context/request_heads.py) · [Interventions](spatial.py)

Keep the entire query, pose and history factual and change only what the tested cell receives. Each rate averages two physical draws per case. Other addresses remain live. The table concerns reconstruction of the true terrain when it next enters sight.

| Response | 286 changed returns | 96 stable | 96 stable, previous view obstructed |
|---|---:|---:|---:|
| Intact | 85.5% | 94.8% | 97.9% |
| Another place at each correct time | 29.2% | 46.4% | 54.2% |
| Correct place, values rotated through time | 38.8% | 95.3% | 97.9% |
| Move contents and their features together through time | 48.3% | 93.8% | 97.9% |
| One frame-wide request in place of the local request | 80.8% | 94.8% | 95.3% |
| Use another cell's request | 78.8% | 94.8% | 94.8% |
| Latest eligible observation | 85.3% | 93.8% | 85.4% |
| Equal average | 45.5% | 98.4% | 98.4% |
| Empty focal answer | 42.5% | 77.6% | 77.6% |
| Remove variation in explicit age, retain order | 83.6% | 94.8% | 97.9% |

For changes, spatial reassignment costs 56.3 points [50.7, 61.8]. Temporal reassignment costs 46.7 [41.3, 52.1]. Using a frame-wide request costs 4.7 [2.3, 7.3]. These are separate interventions and their effects cannot be added. The last age ablation leaves chronological order available to two of the heads. It is not an erasure of time.

**Much of the problem has already been solved by the address.** The median number of candidates on changes is 54, more than the 32 in the diagnostic. But the median fraction already showing the current answer is 38.4%. On stable returns the median is 100%. On the 508 nonstandard cross-life questions for Mamba the median candidate count is 2,899 and only .50% of entries are informative under the target criterion. The two tasks therefore differ in both search and evidence density.

On changed terrain the latest unobstructed answer was usually right. The newest-only intervention tied on terrain class (−.17 points [−3.82, +3.50]) but had .0216 higher local MSE [.0025, .0430]. When the last observation was obstructed, taking it alone cost 12.5 points [6.8, 18.8]. On stable terrain averaging was actually stronger. In the exploratory subset where fewer than a quarter of prior entries showed the updated answer (95 cases), the learned reader lost 8.95 points to newest alone. Even the good reader struggles when old evidence is overrepresented. The results support selective estimation of present state from repeated sightings. They do not demonstrate arbitrary episodic lookup.

[Paired statistics](denoiser.json) · [Raw physical predictions and read weights](spatial.npz) · [Candidate counts](sizes.json)

## Is correct earlier evidence receiving a learning signal?

I re-ran the trained Phase 3 network on its 752 earlier-life opportunities and differentiated natural next-step predictions back to the inserted memory response. For each case I identified all usable **earlier** sources for grading. The maximum difference in their measured mass against the earlier binding audit was below 5 × 10⁻¹⁰. The maximum RMS difference in the resulting prior was .00633 or less. All calculations preserve the memory input available at the time of the original question.

On 508 cases where the old rule would give the wrong counter value:

- The affected cell's contribution to the whole frame loss produced a gradient at the Mamba read with median norm **.93 times** that of the whole frame gradient. This ratio of vector lengths is not an additive fraction. The median cosine was .96. There is a strong local error at these particular times.
- Even if we could transfer mass directly, the local derivative of the whole visual loss preferred the mean of informative earlier transitions to the mean of other earlier interactions in **51.8%** of cases [46.4, 56.8]. Using the affected slot alone gave 51.2% [46.1, 55.9]. Its average informative-value percentile was 49.9%. The actual learned attention-logit gradient would increase the relevant logits together on 48.0% [43.6, 52.7]. Some subgroups differ and the result is local to a trained, already collapsed read.
- The informative set received a median **3.4 × 10⁻¹²** total weight even on the best of four heads. The median share of absolute visual routing-score gradient reaching those rows was .0017%, versus a .50% median share of available entries. These medians are highly skewed. The mean gradient share was .365%. The absolute gradient summed over all routing scores was itself a median 9.56 × 10⁻¹⁴ per question.
- At the saved group scales, the one-step joint reward and continuation gradient at the same residual had a median norm 88 times the two-draw visual gradient. This is a local comparison of two contributions, before averaging many examples. Other losses, temporal offsets, gradient cancellation, optimizer history and shared parameters prevent inferring a global percentage of training from it.

The mechanism is consistent with three simultaneous obstacles. A rare event produces a large error. The local prediction pathway has not learned a reliable direction from the supplied event to the desired change. The reader has already made most old events nearly unreachable. Opening a gate or changing one loss coefficient alone would leave other failures intact. These measurements cannot establish the order in which the failures developed.

The archived trajectory adds evidence about timing. By update 100, only 24 training opportunities contradicted the usual rule out of 51,200 frame positions. By 240 there had been 66. Average softmax empty mass in updates 191–240 was about .81. On the held panel, head two's conditional first-choice success improved from 75/752 at update 600 to 92/752 at 1,800. The actual mass on informative entries fell from .001595 to .0000000727. Better relative ranking and worse usable access coexist. This is not proof that the null alone caused the problem.

[Gradient estimates](pressure.json) · [Per-question derivatives](pressure.npz) · [Training exposure and ranking](trajectory.json) · [Gradient calculation](pressure.py) · [Prior intervention at the physical decoder](../20261219_belief_audit/RESULTS.md)

## What survives the value projection?

Give the decoder the earlier source. Use the same two nonlinear decoder fits and evaluate the visible increment, grouped by counter type. Random projections are repeated with two fixed matrices. With rare-event labels used only to fit and evaluate these disposable probes, the native decoder's predictions reproduced the earlier archive.

| Supplied representation | All 752 | 508 conflicts | 593 distinct sources |
|---|---:|---:|---:|
| Trained 256-channel value | 48.5% | 41.7% | 49.8% |
| Trained 256-channel output | 15.4% | 9.7% | 17.2% |
| Random 256-channel projection of the transition | 51.9% | 44.1% | 52.7% |
| Random projection of two peripheral views only | 67.2% | 61.9% | 67.8% |
| Random projection of the observation difference | 87.8% | 85.1% | 87.5% |
| Random projection of the peripheral difference alone | 95.3% | 94.8% | 95.3% |
| Random split of 128 before and 128 difference channels | 76.2% | 72.7% | 76.6% |

The observation difference gained 35.9 points [31.6, 40.1] over the whole random projection. The output projection has 90% of squared singular energy in only 11 directions. Simply adding dimensions is not the only way to retain a small change. With this specific readout, irrelevant variation, how evidence is expressed and the learned compression all matter. Nothing here proves information is irrevocably destroyed.

These interactions have predictable screen geometry and slowly changing backgrounds. A raw image difference also sacrifices persistent information, and different gaze windows are not registered to each other. This is evidence to test an innovation representation alongside the original experience. It is not a reason to replace the store with raw frame differences or hard-code counter channels.

[Matched values and controls](valuescore.json) · [Classifier results](payloads.json) · [Paired guesses](payloads.npz)

## The same real return through two routes

On the same physical targets I repeated the complete Mamba history with the archive read disabled and crossed this with removing the current cell's spatial answer. The rest of Mamba is always running. The reported age checks found that every one of the spatial observations was available to the Mamba read as part of a legal transition. This does not mean the two consumers see the same question. Mamba's current read is issued at its percept token before seeing the current command. The physical predictor already has the command and registered target pose.

| Correct class | Both | Spatial only | Mamba read only | Neither |
|---|---:|---:|---:|---:|
| Witnessed change | 85.3% | 85.3% | 42.3% | 42.3% |
| Stable | 94.8% | 94.8% | 77.6% | 77.6% |
| Previously obstructed | 97.9% | 97.9% | 77.6% | 77.6% |

The spatial contribution on changes was +43.0 points [37.9, 48.1]. Mamba's extra archive read changed mean accuracy by 0.0 points [−.52, +.52]. With the spatial answer removed there was no rescue. This result concerns the fitted memory branch. It says nothing against the utility of ordinary recurrent belief. [Crossover](exact_cross.json) · [Paired values](exact_cross.npz)

A further reason to test the recipient comes from the earlier [decoder intervention](../20261219_belief_audit/RESULTS.md). I decoded those stored samples again. On 71 drinking conflicts with two held draws each, a diagnostic target-directed alteration of the current local record gave the desired counter on 126/142, versus 1/142 factual and 2/142 after allowing a target-directed prior shift at half its norm. The record intervention fabricated a count chosen using the answer. It cannot serve as a solution. It does reveal that the decoder readily follows the current local count but has not learned the changed law through the global prior.

## What transferred without the recall task?

The natural gaze comparison contains **no age questions or demonstration targets**. Fit from scratch under the existing visual and joint outcome objectives on 8,185 TRAIN moments, stop on 1,367 validation moments and integrate the resulting look probabilities against all 224,371 recorded choices in 1,009 DEV games. The two held-out prediction channels below use the ordinary sample of 1,009 moments. A positive difference in nats would support the extra reader.

| Reader versus independently fitted head on the same integrated world features | Visual | Joint reward and continuation |
|---|---:|---:|
| Original extra query | −.000042 [−.000117, +.000031] | −.000299 [−.001901, +.001040] |
| Time and normalization | −.000149 [−.000230, −.000070] | −.000155 [−.001234, +.000906] |
| Modulation only | −.000075 [−.000155, +.000002] | +.000308 [−.000271, +.000946] |
| Time and modulation | +.000017 [−.000061, +.000094] | −.000175 [−.000898, +.000427] |
| Time, normalization and modulation | −.000095 [−.000182, −.000011] | +.001058 [−.000560, +.003774] |

**No branch passed.** The actual two-change version that solved old recall did not beat the matched reference on either primary score. Its changed-reward score fell .00913 [−.01344, −.00510]. The modulated, normalized and timed branch lost .05397 on death continuation when its own response was denied, and .00437 when earlier values were rotated. But it did not beat the model trained without the branch (−.00229 [−.01080, +.00450]). A same-weights intervention can establish reliance even when another system without that pathway performs equally well.

I separately tested a learned comparison between the incoming action, already observed before looking, and actions in the stored transitions. The full list was kept. Shared cues helped in the explicit assay. On real prediction, initial alignment followed by independent learning yielded −.000028 [−.000115, +.000057] visual and −.000220 [−.001530, +.001170] joint versus the no-query reference. The nonzero-reward panel lost .00598 [−.01152, −.00037]. Against independently initialized cue embeddings the visual score improved .000155 but joint score fell .000925. Keeping the embeddings shared also failed the ordinary score criteria. The incoming command is just one possible cue. This does not establish that all information needed by the eye is contained in the current view.

[All score comparisons](natural.json) · [Recorded per-example differences](eye_scores.npz) · [Natural cue transfer](predict.json) · [Fitting histories](fits.json)

These are trained heads on archived features. They establish no end-to-end eye, long-term calibration, self-fed dream or live-play improvement. The measured window ends at observation 255 or earlier. These limitations matter particularly when extrapolating to persistent experience.

### Reliance on old content

I kept the most recent entries intact and changed only older bindings in the same fitted gaze heads. For time plus modulation, intact versus rotating the full value list gained .00495 nats on deaths. Against rotation of only entries completed more than eight steps ago it gave −.00148 [−.00538, +.00084]. Against a constant answer from validation it gave −.00232 [−.00552, +.00046]. This does not establish a need for older details. There are small effects on other subsets. With timing, normalization and modulation, earlier-than-eight rotation cost .00054 on changed rewards [.00010, .00103], but replacing the entire response with its validation mean improved changed-reward score by .00431. Read dependence, appropriate ranking and net benefit over a cheaper model are distinct. [Full interventions](dependence.json)
