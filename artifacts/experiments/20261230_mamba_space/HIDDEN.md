# Reconsideration when both targets are gone

Keep all [original tests](../20261229_spatial_learning/RECONSIDER.md). Their proposed observations and scoring groups were frozen before looking at the model on these interventions. The earlier [unannounced sensor change](../20261229_spatial_learning/AFTER.md) checks a different question. Run that one with the direct and combined original fits.

For the explicit update, use its exact recorded proposals twice, suppress the targeted or alternative comparisons in the spatial update only, and check the two ways of running the recurrence against one another. The neural inputs are unchanged. Include the corresponding observer whose update uses no general belief input.

For the direct head, and separately for Mamba's part of the combined head, there is no explicit geometric write to remove on that path. At each of the selected steps **omit the affected comparison from the sensory input to Mamba**. Zero its contribution after the shared encoder using the original coefficient for the other view. The body signal, actual dates and scene, fixation, choices, score and archive observations are fixed. In the combined variant, leave both comparisons directly available to the structured calculation. Only the path through general belief is disturbed. Run the recurrent world again on real history, preserving every downstream change to the neural state and its moment memory. Do not change earlier actions, pose tags, range, motion, stored points or any earlier frame. Preserve a mask with zero effect and compare with saved native fields. Verify all variants are identical at every step up through the first omitted input's own forecast. Compare an actual effect on the features to a useful effect on distance.

Measure the error in meters in the distance **between two hidden locations**, using object centers and the fixed sensed ray endpoints separately. The held interpretation is the one just as both are gone. The later estimate must both improve over holding it and be better with the relevant comparisons than without them. The count-matched alternative suppresses other comparisons of similar age during the same interval. Report the stricter sample with neither target ever retrieved in a later sensor comparison. Earlier evidence remains in neural history and in the general archive. A targeted effect, even when harmful, shows influence. To claim successful revision require a benefit with whole-walk uncertainty on both metrics, repeating on the 96 separate severe-drift probe walks. The original DEV panel has been consulted in prior studies. The strict groups are small. No migration of a cue learned with a supplied object name into the model.

If a later purely neural fit shows a real gain on the motion question, also test it on the same hidden-place cases. Otherwise report its unmanipulated placement and measured changes. Do not interpret a failure of a direct output with no measurable correction capacity as a diagnostic of a maximum biological or neural ability.

### Preflight

The first check compared one stream with four copies in another kernel invocation. Even *before* the chosen event, that changed the exported state (peak field difference .02255). I rejected these results and required the same batch size, sequence length and layout as the original replay. Use the same two copies for the intact calculation and for the pair of alternate histories. The [device check](neural_checks.json) verifies exact zero effect on the prefix and an actual neural response at the first omitted cue. It also checks exact zero effect on the local update that has no route from the neural output. Each full recorded DEV history must continue to agree with the original saved field. The selection was not changed. This test on one example checks wiring, not the effect on distance.

## A strict subset warrants replication

The original recovery analysis completed before the neural suppression study. The all-case distances do not support reliable improvement. One narrower outcome does. Of 988 queries, 60 were both the last eligible question per object pair within a walk and had no later comparison opening a view of either target under either instrument. There, the combined model improved object separation by 3.63 cm relative to holding at recovery and 2.28 cm relative to keeping the bad instrument. Both intervals excluded zero. The corresponding ray differences were 4.33 and 2.57 cm. The direct neural read did not show this pattern. A favorable subset among many dependent measures is not sufficient to claim success.

**Before preparing a second recovery panel**, reuse exactly the same procedure on the other 96 ordinary probe walks that have the frozen detector's stored reports (shards 134–135 and 140–141). No turn-only walkers or FINAL data. Use the original time of change after 500 steps for the first pair, and alternate 350 or 650 by slot and shard for the last pair, as before. Same sensor draw procedure and threshold. Keep every eligible case and use the strict subset above as the replication question. Require both distances to improve both against the held interpretation and against continued poor measurements, with whole-walk intervals excluding zero. Report point estimates, number of contributing worlds and widths when underpowered. Apply the same comparison to the local and original direct fits. Other prior studies have analyzed these recordings. This is specifically a replication of the change-of-instrument effect across different walks. Do not switch episode selection or thresholds after seeing the sample.

## First recovery result and original structured interventions

[Direct model](../20261229_spatial_learning/later_study_direct.json) · [Combined model](../20261229_spatial_learning/later_study_joint.json). Errors in the 988 questions are measured in body-relative coordinates for observer distance and by the magnitude of a displacement for the space between two remembered sites. A recovered sensor tells the agent only about future self-motion. It never sets the pose to the truth.

| Signed change in absolute error with recovery, cm | Direct | Combined |
|---|---:|---:|
| Observer-relative error vs continued drift | −50.56 [−64.84,−35.05] | −51.56 [−64.99,−36.32] |
| Separation vs continued drift | +0.003 [−0.040,+0.047] | −0.48 [−2.25,+1.47] |
| Separation vs held interpretation | −0.82 [−4.53,+2.27] | −2.84 [−6.31,+0.61] |
| Distance between two original ray ends vs continued drift | −0.01 [−0.04,+0.03] | −0.55 [−2.41,+1.51] |

The observer numbers benefit mechanically from receiving better odometry. Holding the same revised path and letting only the direct interpretation evolve gives +1.51 [−2.17,4.61] cm. For the combined interpretation this gives −6.99 [−12.30,−2.80] cm. A moving observer and the relative geometry of two missing sites have clearly different readings.

**Removing only the geometric writes linked by later wall measurements.** When both old sites are invisible, the combined fit's final separation error differs from its held estimate by −1.35 [−4.10,1.35] cm on the first 723 episodes and −0.61 [−3.03,1.99] cm on the second 711. It does beat the original unadjusted reports by 9.28 and 8.85 cm, respectively. The time of that improvement matters. The effect of retaining the later linked evidence versus removing it is −0.48 [−1.45,0.40] cm and −0.14 [−0.78,0.49] cm. Neither panel gives evidence of reliable benefit from the later updates in these conditions. Keeping the neural input out of the fast update gives small unresolved differences on the same primary comparisons. All subsidiary results, including some favorable subsets, are linked below. Interventions for overlapping episodes were scored separately and resampled together within their own maze.

[Combined, DEV](../20261229_spatial_learning/revised_study-joint_dev_poor.json) · [Combined, other walks](../20261229_spatial_learning/revised_study-joint_probe_poor.json) · [Combined, milder](../20261229_spatial_learning/revised_study-joint_dev_good.json) · [Local, DEV](../20261229_spatial_learning/revised_study-local_dev_poor.json) · [Local, other walks](../20261229_spatial_learning/revised_study-local_probe_poor.json) · [Local, milder](../20261229_spatial_learning/revised_study-local_dev_good.json)

## New 96-walk replication of the unexpected movement recovery

The prefix stayed identical on every eligible walk. There were 1,283 eligible questions in 51 walks. Values are changes in mean absolute error, in centimeters. A negative value is better. Intervals are paired over mazes. A question about **self** uses positions relative to the observer. The **pair** uses only the distance between the two old reports, so even a perfect new camera location could not fix it by itself.

| Model | Self vs continued drift | Pair vs continued drift | Pair vs holding at the switch |
|---|---:|---:|---:|
| [Direct](repair_study-direct.json) | −56.52 [−75.19,−38.58] | +0.03 [−0.03,0.09] | +0.88 [−2.35,4.08] |
| [Combined](repair_study-joint.json) | −55.15 [−71.44,−38.47] | −1.17 [−4.08,2.07] | −2.41 [−6.31,1.89] |
| [Local](repair_study-local.json) | −56.31 [−74.52,−38.77] | −1.67 [−4.79,1.73] | −1.95 [−5.14,1.47] |

There was a 3.79 [0.80,7.31] cm gain in the combined model on the original **ray** distances against holding. The corresponding comparison against continued drift was 2.37 [−0.65,5.11] cm. The combined model also beat holding by 3.06 [0.54,5.60] cm on the 146 distinct pairs, ignoring whether the target views were reused. Neither establishes the stronger result.

**The strict finding did not replicate.** On the 62 separate pairs with neither target in any newly proposed view, the combined gain was 2.08 [−3.26,7.25] cm vs holding and just 0.14 [−3.69,4.15] cm vs continued drift. The ray results were 1.64 [−2.42,5.66] and 1.19 [−2.82,5.45] cm. Earlier gains in locating oneself are real. A dependable correction of the distance between the two hidden places remains unestablished. The small strict sample cannot exclude modest benefits.

[Selection](repair_set.json) · [Implementation](repair30.py)

## Neural contribution of a later comparison

For the *direct* readout, all earlier calculations agreed bit for bit with and without the intervention. Removing the selected later evidence drove a nonzero immediate neural response in all panels. At the final question the average **size** of the resulting change to the predicted line between the sites was only 2.20 mm (DEV severe), 1.87 mm (other walks severe), 2.91 mm (DEV mild). The **benefit** in absolute separation error of keeping the comparison was 0.21 [−0.10,0.53] mm, −0.13 [−0.49,0.22] mm and 0.02 [−0.45,0.51] mm. In a stricter DEV subset of 54 gaps the full estimate improved against holding by 4.29 cm, but keeping the specified comparison had no benefit. In the corresponding 46 gaps on other walks the net change vs holding went the other way (0.48 cm worse). Moving the values and moving them closer to the answer are different tests.

[Suppression program](cues30.py) · [Severe DEV](neural-direct-dev_poor.json) · [Severe, second panel](neural-direct-probe_poor.json) · [Mild DEV](neural-direct-dev_good.json)

For the *combined* readout, the same direct observations continued going into its 48-coefficient update. Modifying just the neural input changed the line by 2.04, 1.99 and 1.61 mm. Keeping the input helped separation error on the two severe panels by 0.10 [−0.12,0.34] mm and 0.22 [−0.02,0.54] mm. Mild drift gave −0.02 [−0.18,0.13] mm. In the two stricter samples both estimates worsened against holding, by 3.05 and 6.63 cm, with wide intervals covering zero. The combined model has a second route for exactly the same information, so we should expect some redundancy. The direct model, without that route, also failed this test.

[Combined severe DEV](neural-joint-dev_poor.json) · [Severe, second panel](neural-joint-probe_poor.json) · [Mild DEV](neural-joint-dev_good.json). These results test a particular way of noticing a wall after the two sites disappear. Withholding that input from Mamba leaves raw pictures and other routes through memory intact. This neither erases all evidence from the network nor estimates an upper bound on what an alternative learning rule could recover.
