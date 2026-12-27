# Does alignment with this particular intention help in real play?

An additional control after the eighth AP1 decision. No AW1 policy has been fit. The existing live comparison substitutes different fitted gaze readouts. That alone could confuse the benefit of a particular training seed with the benefit of the motor message at this instant.

Keep the same controller, world, actor weights, eye weights, sensor inputs and simulator streams as the intent condition. Change **only the provisional message delivered to the gaze readout**. In each batch of 16 simultaneous games, pair the first and ninth, second and tenth, and so on. Give each member the other member's current pre-look message. The actor itself keeps its own proposal, its own memory, and the crop it chose through this intervention. Neither receives the other game's action, observations, rewards or outcomes. As before, step zero has uniform fixation. When either member has died, end the intervention in that pair. Their scores still use each game's own first death or horizon.

The primary extra comparison uses the same seeds and starts as the other live tests. Compare the difference in undiscounted 256-step return for correct message versus exchanged message. Count how often the proposed intervention would change the sampled location under the same random number **on the exchanged run's histories**, computing the alternate index before seeing any patch. After a different acquisition the histories may diverge. Look changes demonstrate transmission, not benefit. Cluster by the two-game pair. Average over policy initializations within each pair before resampling. The original image-only and belief references remain separate checks. A deficit from disruption can reflect an unrealistic message, so it cannot decide architecture by itself.

## If the parent's guard never reopens

In that event the official predictive-eye control is uniform. Add a separate diagnostic run with the candidate that was still learning in shadow at the **end of the AW1 fit**. Compare with the real uniform fallback on the same carried policy and starts. No release decision, adoption or on-policy training is based on this. Do not change the original eye, the lesson tape or any stored state. If a published eye exists at handoff, omit this diagnostic. These readings are supplementary and can use a smaller number of batches if necessary. The frozen comparisons take priority.

[Controller and paired analysis](exchange.py)
