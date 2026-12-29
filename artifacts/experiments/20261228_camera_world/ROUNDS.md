# What do the three rounds actually do for localization?

The same camera can benefit from recomputing a match at a better pose, or from hearing what an earlier question returned to Mamba. These are different architectural claims. Having gradients in all three rounds does not prove either. Test a fixed pilot using its own memory from reset, its train-only post-fit confidence, motion-weighted summary, and signed optical response. No new fit. The comparison uses [the same addresses](crossed.py). Use the 24 development mazes first, report both conditions, then use the other 72 for those interventions where the placement effect is at least a point, or G1 changes by at least 0.25%. Do not delete a layer on this evidence. Relearning a shorter computation could behave differently.

1. **Recenter.** At the start of a segment every surface match has a tentative pose and covariance before any evidence from that segment. Let the second and third collections of evidence ask at this initial estimate. The last collection still filters from the original movement distribution. Keep all three learned transformations, and let Mamba hear all three. This tests the contribution of using an earlier pose and covariance to refine the evidence used in later rounds.
2. **Listen.** Leave the numerical pose chain intact. Hide the outgoing location message to Mamba at the first two rounds. Trust and variance at all three stages still read their own ordinary world-state and local evidence. This asks what following layers lose if the earlier geometric message is missing.
3. **Read the current state.** Exchange the state supplied to the trust/variance projection with the state in a different maze, leaving the optical, motion and spatial evidence untouched. The rest of Mamba continues to operate on its own input. This measures instance-specific use of Mamba. It is not a comparison with the capacity of a different network.
4. **Ask moments.** Replace available prior situation rows with an empty past in all three of Mamba's ordinary moment questions. Preserve the empty path and residual calculation. Keep the place store and geometric read available. This tests the incremental influence of the general memory path, which early learning might barely use.

Each intervention extends through a whole walk so its later consequences can be measured. A null intervention must reproduce scored values. The geometric observation itself must stay out of the forecast of that same observation. Hold the movement instrument, old rows before each intervention, masks, fixation tape, weight snapshot and noise procedure fixed. Compare with the previously stored unmodified replays. The interrupted version is permitted to write different history after the intervention. Report negative and unresolved effects. This is about the learned response of the short training world, not a final navigation test.

## What survived the controls

First I put an observer directly onto the published function. The training package specializes that function when the call begins and refused an unexpected source. I moved the observer inside the specialization. The [neutral control](round_control.json) then matched all 12 arrays exactly, and the intervention counted 192 updates to each stage and 576 ordinary questions for each pair of replays.

For each intervention this table shows the change from an intact agent on 24 mazes with impaired motion. Negative placement means the intervention hurt. Positive G1 means higher error.

| Intervention | Effect on placement in points | G1 change |
|---|---:|---:|
| Match at the initial pose and covariance on every round | −0.855 [−1.612, −0.082] | +0.061% |
| Withhold the first two geometry messages from Mamba | 0.000 [−0.116, +0.125] | +0.013% |
| Give the trust projection another stream's Mamba state | −0.081 [−0.270, +0.122] | +0.002% |
| Withhold all earlier moment rows from the ordinary Mamba queries | 0.000 [0.000, 0.000] | +0.0002% |

Only using the initial pose for every query made a clear difference to this score. It also raised drift by 5.12 cm [2.10, 7.97] with the impaired sensor but reduced it by 1.49 cm [0.90, 2.14] with the accurate sensor. The clean placement changes of all four controls were within 0.082 point. None crossed the predeclared trigger for another panel. The [data](rounds.json) include both conditions.

There is an important qualification to the phrase **Mamba judges the match**. That is how it is wired. Exchanging its state at the trust input while allowing the local evidence through made little difference here. The contribution of the learned, instance-specific Mamba state is unresolved at this early checkpoint. The gains from supplying the correct map, calibrating motion and refining a numerical estimate are real. They do not establish that Mamba reasons across three answers. I would preserve the architecture for the longer run and repeat the interventions at a mature checkpoint. This test cannot decide whether an agent trained with fewer rounds or different tasks would learn the same ability.

[Experiment](rounds.py) · [Re-centering](pilotroundparallel_paired.json) · [No early messages](pilotroundsilence_paired.json) · [Foreign state](pilotroundother_paired.json) · [No past moments](pilotroundempty_paired.json)
