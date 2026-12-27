# What is reused in the final decision?

This supplementary study was specified while AP1 was at 60% and before fitting any policy. Its target is interpretation of the [main comparison](PLAN.md). A command likelihood difference between two independently fitted actors does not identify the route by which the information was used.

Take 48 evenly spaced persistent DEV worlds. Use the earliest and latest of the eight selected windows from each, already in the main test. Use exactly the same 8,192 sampled addresses per observation, with a reserved empty answer. Before scoring anything, independently reconstruct the trained policy's actual and no-memory choices from the saved test, including the prior guess. Validate the interventions on an untrained motor with a deliberately sensitive output. In case of time pressure reduce to 24, matching worlds by index. Use log loss on awake demonstrations and resample entire worlds. Measure the change in decisions alongside loss. Do not judge information content from the number of decisions that change.

## Does the provisional state matter to the second computation?

For carry and split save the actual provisional state. Rebuild the second stage with identical weights, world, available memory and belief. In all variants preserve the original first-token shortcut to the classifier wherever that policy has one. Compare the literal second-stage input with these alternatives.

- Replace all eight carried vectors by the corresponding fresh post-look seed.
- Keep only the first carried vector, giving new seeds to the other seven.
- Give the first a fresh seed and leave the other seven intact.

These interventions also apply to the two readout controls if available. They cover the whole 64-observation test window. Replay of the actual input must agree with intact inference. This is a test of **dependence** in a particular fit. It can disrupt the distribution seen during training. Whether an architecture can compensate for a missing path when given the chance is the separate comparison of full fits.

## How does each policy use its questions?

Keep all causal world history and evidence available in the policy. For each of the four primary policies, compare its intact answer with each of the following.

1. An empty direct memory for the motor alone.
2. Questions recorded when the motor got no answer, now allowed to retrieve and use real evidence. This cuts earlier answers' influence on **what gets asked**, while accepting answers in every layer. Replaying the actual questions must reproduce the original computation.
3. The most likely real address per question, weighted by the original probability of accepting an answer. This preserves the option of no answer.
4. A shared mixture of the real addresses within one bank and one layer, still respecting each question's acceptance probability. Never pool a pre-look question with a later question.

Use a common explicit FP32 score reduction for the last two tests and compare each against its own literal dense control. Keep the native GPU path for the others. Bound the effect of replacing the original reduction by the dense one and retain that estimate. The two last interventions change the query contents returned, so all subsequent decisions may change too. High sensitivity is not evidence that the retrieved memories actually improve decisions.

[Investigation code](handoff.py) · [Paired report](routes.py) · [Earlier maze study](../20261226_query_speed/FOCUS.md)
