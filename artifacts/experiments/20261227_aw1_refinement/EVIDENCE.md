# Does the correction use new visual evidence?

Specified while AP1 was at 66%, before any AW1 fit. The main [49-window test](MEASURE.md) varies which fixation is taken. If changing the fixation changes a command, it may be enough to know the address. For the motor question, we also need to know whether a better view at a fixed address improves the *same* decision. And new detail can affect the decision through a corrected belief, the current visual tokens or both.

Use the same single-life DEV episodes, held-out commands, first and second 64-step blocks, common causal memory offers, and ordinary noise as the 49-window test. For a given location and history build both a sharp patch and a low-resolution version at the same location. Cross two inputs to the motor.

| Body of evidence | Sharp | Degraded |
|---|---|---|
| Current visual computation | Actual details in the nine current fine tokens at each layer | Details replaced by their low-resolution version |
| Belief after fixation | Incorporates the sharp patch | Incorporates its low-resolution version |

All other evidence stays fixed. A crossed input can be out of distribution. Use it to localize transmission. Only the two consistent conditions are physical observations. In particular, a difference between the sum of separate effects and the whole effect does not identify a causal hierarchy.

For each of the four primary policies measure mean gain in log probability of the demonstrated action, change in accuracy, and fraction changing the preferred action. Average locations under uniform random fixation and also report the parent's actual predictive policy (including any legitimate fallback). Report how much of the benefit arrives when only belief receives the sharp patch or only the denoiser receives it. Compare the earlier held-out estimate for carried tokens with both routes sharp and with both degraded. The independently trained before-only policy is a negative control if available. Check that all proposed pre-look tokens are independent of every current crop. Cluster all contrasts by episode. Count the 49 locations as alternatives on one moment. Use at most the same 256 episodes and give both policy initializations the same test set.

[Implementation](evidence.py) · [Scores](acuity.py). This is supplementary to the predeclared decision and play comparisons. It uses pre-existing observation pairs. It cannot change the parent, motor fitting, deployment, or teacher.
