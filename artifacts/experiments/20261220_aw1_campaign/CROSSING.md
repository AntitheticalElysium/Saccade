# Attribution after live A2

The live direct policy's own world improved visual log score by 0.0224. Its within-state one-crop advantage over uniform differed from endpoint by only 0.0002. There are at least two explanations. The policy may give a useful sequence of measurements, or its training trajectory may have led to a better visual world regardless of the policy at use.

Evaluate the three trained eye heads in each of the three already trained worlds. Add a common uniform tape across all three worlds and verify that the actual window IDs match. Use identical environment histories, positions and random tapes, reacquiring each sharp crop on those histories. Measure visual, outcome and event log scores. Average each head contrast across worlds with equal weights. Average each world contrast across the three trained policies with equal weights. For direct and endpoint also decompose their observed difference exactly by averaging the two possible orders of substitution. Preserve the paired episode as the unit. This is an exploratory diagnostic of deployment and co-adaptation, not a new training run or a second independent seed.

## Extension after the matched temperature control

C2 alone beat the equal-temperature arm on both vision and death log scores. Repeat the two-by-two policy swap between C2 and each of 00 and warm_00. The intercept-only versions ignore the motor state. Keep the motor with its world in each case. Close the accounting by averaging the effect of exchanging policies across both bodies, and of exchanging bodies across both policies. The exact decomposition identifies the source in these fitted models, not the cause of between-training variation. No additional training or selection.
