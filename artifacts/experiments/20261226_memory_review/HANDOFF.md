# Can the new controller use a correct answer?

This exploratory diagnosis follows the weak instruction response and successful color-template test of the 2,500-update pilot. The 5,000-update maze checkpoint has not been seen. The official handover condition filters *all* heads to the requested small area, denying the rest of the route in the same intervention. Its failure would be ambiguous. Use a direct comparison in which a good answer and a plausible rival enjoy equal privileges. Never edit an existing checkpoint or train anything.

On the sustained, legal pair set, hold one branch’s full history and current goal fixed at each choice. Record the real key/value pool, normal answers and preceding motor cache. Process each current choice in isolation with those earlier states. Within an instance only the answer or visual part of the question changes. Repeat in the other legitimate goal history. Use the same causal and sample checks as in [the instantaneous test](CUE_TEST.md). Score only the 386 selected pairs. A check replacing the normal answer by itself must leave choices unchanged apart from documented CPU rounding.

Three tests of increasing privilege, each done with the **correct** and the **other known** cue. The first template comes from the goal color by the same encoder as the experience being compared. In the last test only, the original segmentation indicates a sighting. No simulator action advice enters an intervention.

1. **Compatibility.** For each question at every round, point only the two look components in the direction of the template in the pilot's existing angular spaces. Preserve their lengths exactly before numerical rounding. Preserve the other fields, sharpness, timing and weights. The treatment is a change to the internal comparison. The explicit instruction remains fixed.
2. **More strength.** At the first round only, in each motor token on either side of the glimpse, take the head with the greatest original weight on the visual look. Give that comparison the same direction and total strength 64 (32 per view, from the highest initial visual coefficient of the preceding motor). Preserve all the other cue components, heads and rounds. This is an out-of-distribution operating point. Do not tune it on results.
3. **An actual answer.** On the same first-round head replace just its returned value by an offered, visually confirmed candidate of the selected target, best angular match among those offered. With no such entry retain the normal response. Record the coverage. All the other heads retain normal access, including to walls and non-targets. The original values served by the model are used without adding coordinates or an answer label. A diagnostic with ground truth at selection is a positive control for the ability to use the contents, never part of the proposed policy.

Report control accuracy, switched choices, simultaneous correctness, and the log odds of the proper command versus the conflicting one, averaged over the two assignments. Compare the correct intervention to the wrong one and also to unedited behavior. For strength and compatibility, verify whether target mass actually increases. For all, show how later questions change. Neither a positive nor a negative establishes what the same architecture learns when trained to work with a different prior. This is a test of the existing decision pathway.

## Results

The direct intervention starts from the **5,000-update joint policy**. This is the sharpest distinction I can make in the existing agent between a request that fails to point to the target and a retrieved answer that fails to guide movement. Both true and rival target patches were in the actually offered memory in **385 of 386** pairs. The explicit single-step reconstruction agreed on all **772** factual command choices with the full CPU histories, maximum logit discrepancy 0.000522. Replacing an answer by itself was identical. The “other” condition provides a real, conflicting target from the same scene.

| Question or answer intervention | Both commands right, correct cue | Both right, other cue | Correct vs other cue, single-command advantage | Correct vs intact, single-command advantage |
|---|---:|---:|---:|---:|
| Unedited | 17 | — | — | — |
| Rotate the look comparison, keep scale | 23 | 16 | +1.81 [−0.43, 4.50] | +1.17 [−0.46, 2.87] |
| Strong look comparison in one head per token | 19 | 12 | +2.46 [0.84, 4.71] | +1.04 [−0.67, 3.10] |
| Supply an actual confirmed sighting in this head | 18 | 12 | +3.50 [0.53, 7.72] | +1.04 [−1.40, 3.43] |

Those last two columns are percentage points in agreement with the relevant teacher command, averaged over both instructions. These are different contrasts. Causing less damage than a plausible wrong answer is a useful signal. It is weaker than an improvement over the unaltered policy. All intervals on getting *both* commands right versus the natural controller include zero.

The extra strength did change **selection**. The affected heads assigned 29.6% to actual target patches with the compatible cue, against 2.3% normally and 0.3% with the wrong one. Supplying the confirmed answer shifted the correct command's log odds against the rival action by +0.124 [0.069, 0.192] nats compared with the wrong answer. It also moved subsequent queries. The relative change in the second-round query vector was 25.3% [22.0, 28.2] in norm. The control with a wrong sighting moved subsequent queries by a similar amount. This demonstrates re-entry in the motor computation. It does not show that the second query solved the route.

**Interpretation.** The story “the policy only lacks a pictured goal” is incomplete. Current comparisons do respond to a compatible cue, and some information reaches action. The main behavioral failure remains after a privileged correction at this point in the network. A well-formed location can still be unusable if one only learned to use the representation of a recent motion or a situation. A hand-inserted value may also arrive in a head with a different learned job. This intervention is deliberately narrow and out of distribution. It does not rule out a motor that learns with a compatible cue from the beginning, a controller using several coordinated answers, or a later training phase.

[Code](handoff.py) · [Measurement](handoff_scores.py) · [All intervals](handoff.json)
