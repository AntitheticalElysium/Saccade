# Does a spatial lesson belong in the eye?

**A spatial score can be learned from what is available before looking. I would leave it out of the live objective at this stage.** It taught the eye a little about precise, recent movement. It cost some of the predictive benefit for which the eye was built. This is a result on the frozen original AP1.7, with its limited sense of place. A stronger world or a camera with different optics could change the trade-off.

[Protocol](EYE.md) · [Original eye](../20261230_ap17/eye17.py#L131-L174) · [Counterfactual measurement](eye_capture30.py) · [Matched fits](eye_fit30.py) · [Full test](eye_original_trained.json) · [Per-maze values](eye_original_trained.csv)

## What the eye knows

At the time it chooses, the candidate has the current coarse picture, views of the prior belief and record, the previous action and its own questions to the shared past. There is no current sharp crop, answer from the future, precise pose or absolute location label in this pass.

The existing teacher scores the next reward and continuation together, and the next fine visual prediction. The spatial head already affects that visual score via the geometry of the next denoiser call. The teacher does not currently score every head separately. The test asks whether directly scoring a look's contribution to the spatial distribution adds more.

The rationale has a precedent in [active sensor pointing](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/burgard_w_1997_1/burgard_w_1997_1.pdf). [Human maze observations](https://pubmed.ncbi.nlm.nih.gov/35503099/) also show that the information people seek changes with the demands of navigation. These results motivate testing the route. They cannot tell us its weight or establish a biological equivalent of this particular loss.

## Same moment, all 49 windows

Use the original recorded histories from reset under the impaired instrument. At each sampled moment, holding the history, action and future noise fixed, let each crop change the posterior and the next forecast. Ask about the same 14 earlier experiences before and after the action. Location, heading, visual detail and outcome scores all come from those same branches. Use the recorded motion to grade each prediction. The test never pays simply for the agent reporting less doubt.

The 1,440 test sites in 96 DEV mazes give 70,560 possible crops. All original window logits and both ordinary credit labels were reproduced exactly. Reversing alternatives on the TRAIN check gave identical branch states. An [independent fixture](eye_proof.json) reconstructs known relative motion and rejects a future-input effect.

- **Best look in hindsight for mean physical distance.** At most 17.06 mm [16.48, 17.67] mean improvement over uniform, across the two states and 14 references. The comparison starts at 5.325 m mean error. Selecting a different best look for each reference age can yield larger numbers, but the eye has to choose once.
- **Best look in hindsight for spatial log probability.** A possible +0.03433 nats per coordinate, worth 4.18 mm [3.42, 4.94] in position. Optimizing the likelihood of a distribution and minimizing expected Euclidean distance ask different things.
- **Best look in hindsight for lower reported uncertainty alone.** Mean physical error increased by 1.71 mm [0.86, 2.55]. This is a warning against rewarding confidence in an imperfect agent. It is not a criticism of entropy minimization under a calibrated model.

[Hindsight estimates and controls](eye_original_potential.json)

## Can it learn what to do?

Fit fresh eyes on 192 separate TRAIN walks, 2,880 moments, all 141,120 crop outcomes. Four conditions share the same three paired initializations, pre-look inputs, 900 optimizer steps, mini-batches and three output rows. The first two channels are the original objectives in every fit. The third is either silent, spatial log accuracy, spatial log accuracy assigned to the wrong windows within a site, or negative distance. All channels are centred across options at the same site and normalized by their own TRAIN contrast scales. These are fits on a fixed world, with more labelled crops than the in-training shadow candidate. Compare each to its matched control.

The table shows expected improvements over a uniform look under the actual stochastic policy, averaged over the paired seeds. Larger is better in each column. Spatial and detail are log scores, distance and heading are reductions in physical error.

| Eye | Spatial, nats/coordinate | Distance, mm | Heading, degrees | Detail, nats/value |
|---|---:|---:|---:|---:|
| Original AP1.7 candidate | −0.00067 | +0.247 | +0.0089 | +0.00675 |
| Matched two-credit fit | −0.00173 | −0.004 | +0.0004 | +0.00748 |
| Add the spatial likelihood | +0.00303 | −0.019 | +0.0260 | +0.00538 |
| Give the likelihood to the wrong window | −0.00155 | −0.027 | +0.0054 | +0.00731 |
| Add physical distance | −0.00196 | +0.105 | +0.0036 | +0.00712 |

**Likelihood is learnable.** The gain over the matched control was +0.00477 [0.00423, 0.00534], positive for all three seeds. It was +0.00458 [0.00405, 0.00515] over the scrambled teacher, +0.00370 over the original candidate, and +0.00473 when the random references were drawn again. It was larger for the current estimate (+0.00688) than for the subsequent prediction (+0.00265). Holding all windows' uncertainty estimates fixed still gave +0.00475. This is a real change in the central predictions.

**Physical benefit is tiny and concentrated close by.** Over the matched control, mean translation gain was −0.015 mm [−0.255, +0.230]. Heading improved by 0.0255° [0.0104, 0.0409]. For a reference one step old at decision time the gain was +0.52 mm [0.43, 0.61], at four steps +0.88 mm [0.70, 1.06]. At 64 and 256 steps the intervals include zero. A physical-distance teacher gave +0.109 mm [−0.012, +0.228] averaged across references. This did not replicate in sign across the three fits.

**Costs.** The spatial likelihood changed the highest-ranked window at 87% of sites compared with the two-credit refit. It gave up 0.00211 [0.00174, 0.00246] nats per value of the visual gain, about 28%. The paired outcome change was −0.00037 [−0.00081, −0.00003] nats. Only 12 sampled sites had a positive next reward, and the signs of the outcome changes differ between seeds. I would not infer a safety change. For distance credit, the visual loss was 0.00036 [0.00015, 0.00057].

## What drove the spatial score?

With the entropy of each policy matched to its two-credit control, the likelihood advantage was still +0.00471. Removing the third output at scoring took the advantage away. [Temperature and channel controls](eye_diagnostics_original.json)

In an exploratory check, use just the third score from a different maze of the same size and at the same point in the replay. Realign screen locations before the exchange. Keep the other two scores on the original scene. Of the +0.00528 improvement over muting that output in the same fitted eye, +0.00369 survived this exchange. The correct scene added a further +0.00159 [0.00116, 0.00204]. Thus a transferable retinal preference accounts for much of the gain, with evidence for additional situation-specific information. The exchange does not isolate the source of that information. In particular it does not prove landmark recognition.

Lowering just that score to one quarter at decision time helped the spatial score by 0.00101 [0.00079, 0.00122] versus the two-credit fit. There was still no resolved gain in metres and the detail difference was −0.00023 [−0.00044, +0.000002]. This post hoc examination cannot choose a weight. [All weights and site exchanges](site_original.json)

These are single-look estimates on fixed histories. The world never trains on the new policy's looks. The 95% intervals use paired resampling over mazes with the seeds averaged first. They are not a test of policy release, multi-step information gain, or navigation performance. A later experiment would need a specific longer-term uncertainty that a better look can actually resolve and use.
