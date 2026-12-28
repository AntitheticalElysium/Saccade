# Follow-up controls, after the frozen readouts

The internal matrix sketch carries useful past movement and reduces long-hidden bearing error. Its paired assignment result on non-goals is marginal. The first question is whether that effect needs a goal's identity at all.

1. Match the dimensionality (fixed untrained projection, 256 channels). Use the same train/selection/evaluation splits. Include a control with the measured path and prompt/reward history but no pictures. Supply the past steps in the present body frame so that an MLP need not learn long compositions from scratch. This is a strong explanatory reference with privileged *computation*.
2. Read the same sketch after denying Mamba external recall for the whole walk. Repeat with the same sensory input weights but fresh mixers, to measure how much an untrained dynamical system holds accidentally. Use the same diagnostic budgets.
3. Hold the whole walk and outputs fixed, and give a non-goal query the wrong non-goal identity. Also compare a predictor which always gives both items the same direction. A route can be sufficient for good bearing error and fall to chance at assignment.
4. Check whether the cues are weak before or after motion integration. When it has been >=65 steps, a question about **whether a colour was seen** or its place while it was visible has a different burden from putting it in current coordinates. Never use the cue as ground truth at evaluation.
5. The color reader is deliberately a positive control with object labels during its own training and access to every cell. It reads the same periphery and light codes that the archive stores, with the nominal local range and integrated movement. Verify it on prefixes and re-evaluate the answers with the instrument degraded or correspondence broken. An upper bound on legibility is not a result for native recall.

The first training mini-check of the last-mixer assay also suggests large disruption to the forecast. Include that failure in the decision. Any protected adaptation is a separate follow-up, not a replacement score.
