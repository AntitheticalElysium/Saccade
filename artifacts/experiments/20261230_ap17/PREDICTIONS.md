# What the rest of Saccade learned

All numbers below are from the same 96 DEV mazes. Both worlds received 2.56 million observations and started with identical common parameters outside the readers. AP1.6 received exact geometry, including the camera position for the frame it was predicting. In AP1.7 the agent had to predict that view using the previous action state. The main AP1.7 arm below also has severe movement noise. Both have calibrated range for observations already made. Several things changed together, including the memory interface, training objective, motion stream, temporal geometry and microbatch grouping.

[Paired visual and contact estimates](visual.json) · [Original judge](../20261225_grown_together/judge.py) · [Adaptation](pictures17.py) · [Diagnostic eye test](looktest17.py) · [Eye estimates](eye_score.json)

## Drawing

For each agent, a separate colour decoder was fit to the real coarse codes of the 48 monitor worlds, with the same recipe. The agent stayed frozen. An independent simulator panel classifies each surface. The table gives mean squared error on 3 × 3 RGB values per cell, in [−1,1], averaged over all eight signal levels. The 16 ordinary moments per maze are uniformly sampled separately. The selected panel has 48 frames per maze. The ratios and intervals use paired maze bootstrap samples.

| Surface | AP1.6 | AP1.7 | AP1.7 / AP1.6, 95% |
|---|---:|---:|---:|
| Hidden at least 65 steps, 11,349 cells | 0.01154 | 0.02080 | 1.802 [1.735, 1.871] |
| Seen within 8 steps, 218,275 cells | 0.00300 | 0.00463 | 1.543 [1.520, 1.568] |
| Ordinary frames, 124,416 cells | 0.00274 | 0.00437 | 1.593 [1.556, 1.633] |

- Using the **clean** motion instrument at test still gave 1.803 [1.736, 1.872] on the hidden cells. The mild instrument gave 1.802 [1.736, 1.872]. Clean incremental movement is a different input from the exact camera pose AP1.6 received.
- With only pure noise in the current frame, hidden-cell error was 0.02143 versus 0.04211. The historical decoder uses the real frame's global light. Replacing it by the predicted lighting still gave a ratio of 1.965 [1.866, 2.072]. These are one-step predictions from real history, not long dreams.
- The decoder's error on actual encoded hidden cells was 0.00116 versus 0.00131. Representation and decoder differences alone are small compared with the 0.00926 gap between predicted images. Different units and sampling make raw training losses a poor substitute for this comparison.

### Which pathways still mattered?

At each test moment the agent starts with the same earlier observations and committed memories. The treatment operates on the denoiser's nine-frame call. The earlier belief, record and archive remain available. Removing the direct read does not remove every effect of past experience.

| Change during scoring | Effect on hidden error |
|---|---:|
| AP1.6 loses its denoiser read | +83.0% [+76.2, +90.1] |
| AP1.7 loses its denoiser read | +0.008% [−0.085, +0.101] |
| AP1.7 loses the directional score alone | +0.287% [+0.186, +0.382] |
| AP1.7 uses accumulated sensed motion for the history | −0.070% [−0.308, +0.156] |
| AP1.7 uses accurate recorded motion for the history | −0.033% [−0.286, +0.204] |

The last two controls change both the temporal projection and the spatial preference, keep the original uncertainty and require the same learned forecast of the last step. They are not a retraining with correct geometry. They reduced error by about 1.9% on ordinary frames, with little benefit on long returns. Improving coordinates at inference leaves a reader trained under highly uncertain coordinates, with the same sampled exposure.

## Contacts and ordinary outcomes

The reward probability comes from the action-state forecast before observing the outcome. First contacts are the recorded commands that agree with the independent command panel, with previous-step contacts removed. Percentages are probabilities assigned, not success rates.

| Quantity | AP1.6 | AP1.7 | Paired change |
|---|---:|---:|---:|
| Reward probability, 841 first contacts with the requested object | 89.31% | 92.43% | +3.12 points [2.10, 4.16] |
| Reward probability, 377 first contacts with other objects | 17.02% | 14.38% | −2.63 points [−4.51, −0.86] |
| Reward error, nats per step over 96,000 transitions | 0.00602 | 0.00658 | +0.00056 [0.00008, 0.00102] |

The better first-contact forecasts did not carry over to the overall log score. Within AP1.7, denying Mamba its three reads increased reward loss by 0.00014 nats [0.00007, 0.00023]. Leaving it the whole moments and denying patch candidates increased it by 0.00004 [0.00002, 0.00006]. Rebinding the visual bundle to other moments had an unresolved effect. These small differences provide some evidence for predictive use outside localisation. There is no motor in this trial and no navigation score.

## The eye

The candidate remained in shadow. Over 6,928 labelled sites, it saw 55,072 counterfactual crop scores and trained for 2,280 optimizer steps. Its test asks a narrow question. Starting from real histories with uniform earlier looks, what would the learned distribution over 49 possible windows buy in one step? All 49 options were scored at each of 1,440 additional held-out moments by updating the belief and predicting the outcome and fine visual detail. Alternatives share the history, action, random probe window and noise. The branches share the factual current-frame reads, then recompute geometry and the next read. No memory written by a branch persists.

Positive numbers mean better expected log prediction than a uniform look on that same frame. Combined credit uses the training cohort's two fixed normalization scales, so its units do not compare directly to nats or return.

| Candidate | Future detail, nats per value | Joint reward and continuation, nats | Combined credit |
|---|---:|---:|---:|
| Intact | +0.00675 | −0.00027 | +0.914 |
| Direct eye read silenced | +0.00705 | −0.00010 | +0.956 |
| Direct eye values unpaired from their keys | +0.00646 | −0.00017 | +0.875 |

The intact eye improved visual detail [0.00619, 0.00733] with an unresolved outcome change [−0.00134, +0.00047]. Its direct read changed which look ranked first at 47.3% [44.6, 49.9] of sites, but the paired combined credit was 0.042 lower with the read [−0.081, −0.006]. The difference against unpaired contents was unresolved [−0.016, +0.095]. Removing a route after training does not measure the best eye attainable without it. A change in ranking is not enough to serve this candidate. Neither self-selected histories, a formal eye release, motor benefit nor delayed credit was tested.

## Did random sampling hide a useful denoiser?

Availability is a real limitation. Of 11,349 hidden surface cells, 9,944 had an identified earlier measurement that should land in the right patch under accurate geometry. The first candidate sample put at least one such measurement in the denoiser's list for 2,630 of those 9,944, or 26.45% [24.72, 28.21]. Mamba's three rounds included the entire eligible archive. This sampling issue concerns the denoiser.

The first group of mazes motivated a follow-up with the same frozen checkpoint. For each case, take the same four draws of the candidate sampling procedure across comparisons (the original draw and three additional independent draws). Keep the belief, observations, recorded notes, view prediction and image noise fixed. Each individual draw included qualifying evidence 26.67% of the time. At least one of four included it in 60.62% of cases. The scorer never inserted a correct sighting.

In 5,678 cells both conditions occurred. Average across draws per condition within each such cell, then compare the same cells.

| Earlier geometry through the previous step | Included | Absent | Error saved, 95% |
|---|---:|---:|---:|
| Learned | 0.0236695 | 0.0236687 | −0.0000008 [−0.0000073, +0.0000062] |
| Accurate recorded history | 0.0236268 | 0.0236230 | −0.0000038 [−0.0000107, +0.0000033] |

An additional passive reading reconstructs attention at zero signal using the query and key vectors. Within the ten samples offered from the same earlier frame, the qualifying patch received 0.87 times an average patch's weight [0.85, 0.90]. At the third read it reached 1.11 [1.07, 1.15]. In total, about 9.3% of attention mass on the inspected cases fell on old *patches* outside the block. The effective availability of a relevant earlier observation is therefore worse than mere inclusion in the list suggests. These weights use a separate softmax calculation in full precision on rounded inputs. They are descriptive. The colour comparison uses the actual model output.

The sample is a weakness of this implementation, but increasing its size at inference has no demonstrated ability to fix the problem. The paired offer comparison changes other candidates too, and is conditional on having sometimes seen an eligible observation. It cannot settle how the same architecture would develop under different training coverage.

[Availability test](offers17.py) · [Attention check](offer_trace17.py) · [Paired results](offers.json)
