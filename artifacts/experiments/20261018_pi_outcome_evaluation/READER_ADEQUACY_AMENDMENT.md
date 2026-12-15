# Reward-reader positive control

Declared after the first TRAIN-AUDIT reader results and before any DEV outcome forecast. The joint post reader for D at reader seed192 has TRAIN-AUDIT canonical reward MSE .03207, versus .02280 for zero reward, despite terminal AP .9983. Seed191's reward MSE is .01682. This seed dependence makes reward-reader adequacy unresolved; it must not be attributed to a frozen world's information loss.

Add exactly one **reward-only positive-control recipe**, post-state route only, to all three worlds and both reader seeds. Use the identical architecture, initial parameters, FIT tape/minibatches,2,000 updates, optimizer and RMS balancing for the reward term; omit continuation from this control's loss. Preserve every original joint-reader result. No architecture search, endpoint selection or DEV fitting. AUDIT motivated this probe check and is now explicitly diagnostic development evidence, although none of its rows enters fitting/calibration.

Score the reward-only reader on actual AUDIT successors, the matching real broad-fork successors, and the main15-frame world's generated **H1** successors. Use the same generated paths without repeating a world rollout. Mix reward-bin probabilities across sampled paths before the canonical twohot score. Its continuation output is untrained and must never be used for survival or policy evaluation. The joint post-reader H16 death forecast remains the primary endpoint.

A reward-only gain identifies a limitation of the joint head-fitting recipe under this budget, not specifically RMS balancing and not a world-model defect. An unrecovered failure leaves reward-based conclusions limited by the reader. This does not introduce a proposed world architecture or authorize actor training.
