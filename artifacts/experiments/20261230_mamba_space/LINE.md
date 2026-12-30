# Is the old line becoming more accurate in direction, length or both?

A decomposition of the registered distance question motivated by the partial results. Keep the net distance change and the later evidence tests as the criteria for **metric** revision. Here consider an adjacent question before examining the new vector scores. Could the shape of the map be unchanged while the agent aligns a line between two old sightings better with the direction it now faces?

Let the physical displacement from the observer to an old measurement be an uncertain vector in the observer's current frame. Conditional means of the two old vectors, computed from a common belief with the same axes, have an appealing property. Their difference is the conditional mean of the corresponding directed line between the two old sites. The observer's translation cancels. This suggests the original earlier-to-present objectives can in principle teach about pairs without a separate pair-memory task. The biological implementation is not specified by this identity.

There are caveats. If the observer's orientation is uncertain, the vector can be spread across directions. The length of the mean vector can be smaller than the mean length. Moreover the implemented objective is a heavy-tailed likelihood with restricted uncertainty, not a square loss that guarantees conditional means in the population limit. A rotation of the whole map changes a line relative to the observer without changing its length. Improved pointing is insufficient to show revision of the distance itself.

On the same eligible gaps, use exactly the previously selected two earlier observations. The present observation for the judge is still withheld. The direct target closest to the teacher is the **directed displacement between the two old camera centers**, expressed relative to the observer at the last question. Also test the original surface points and the two object centers. Compare the present answer against holding the one at disappearance, evaluating both relative to the same final orientation and positions. Compare the lengths independently. Verify the original distinct-pair distance errors down to the individual walk and the identity of subtracting two individual displacements against evaluating the difference of their time codes. No changes to the model. Use both new worlds and all three panels of the earlier repeat, with severe drift as the primary case. Keep the decisions in [REPEAT](REPEAT.md) unchanged.

## Reading

[Direct](line_development-young.json) · [Structured](line_development-youngjoint.json) · [Calculation](line30.py). The original distance summaries and the decomposition via individual estimates agreed at every walk. The maximum disagreement in a per-walk distance sum was below 0.000000001 m. Values below are improvements in mean Euclidean error of the directed line, in cm relative to holding the same earlier estimate, under severe drift. The target in both readings is expressed in the orientation the **observer now has**. Both endpoints are hidden.

| Origin of the line | DEV | First repeat | Second repeat |
|---|---:|---:|---:|
| Structured, object centers | +4.87 [2.61,7.09] | +1.24 [−1.12,3.68] | +3.14 [0.85,5.41] |
| Structured, original ray endpoints | +4.67 [2.28,7.03] | +0.96 [−1.36,3.36] | +3.32 [0.78,5.84] |
| Structured, original camera centers | +4.40 [2.06,6.73] | +0.81 [−1.56,3.26] | +3.30 [0.77,5.81] |
| Direct, object centers | −0.13 [−0.72,+0.44] | +0.38 [−0.10,+0.85] | −0.16 [−0.73,+0.44] |

For a predicted vector a and the true vector b, squared error splits exactly into squared length error and an angular contribution, 2 (‖a‖ ‖b‖ − a·b). In the structured world the changes in mean squared vector error on object centers were −0.219, −0.023 and −0.151 m². The angular terms account for −0.165, −0.034 and −0.125 m² respectively. Most of the change on both convincingly positive panels is better orientation. This exploratory result suggests some realignment relative to the current body. None of the three directional targets passed on both independent repeats. The stronger claim about lengths remains unproven. It would be wrong to say there was no evidence of any change at all.
