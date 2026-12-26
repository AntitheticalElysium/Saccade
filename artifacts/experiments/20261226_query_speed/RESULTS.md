# Faster shared retrieval without shrinking the available past

26–27 December 2026 · [Motor-free AP1](../20261227_ap1_shared/README.md) · [Action and fixation](../20261226_motor_and_eye/RESULTS.md)

**Decision.** Retain the shared learned key for the full test, allow all the ordered reads, and keep the null choice, the soft mixtures and parallel questions. Pretrain the world without imitation. Use faster operations in the world and the eye. A shorter list of places, a fixed key or one winner per question would each be a separate architecture test.

## What was made faster

For this GPU the main changes combine the small operations that form a query and its derivatives, select the shape-specific reduction for the same ordered candidates, eliminate redundant conversion and copying of attention inputs, project the record once, and reuse the work of the current-frame eye and belief passes. Two temporal attention masks still do distinct jobs. The new implementation accumulates their two derivatives together before rounding. Address selection on the camera body has a separate equivalence test, since different floating-point rounding near a pixel boundary can change **which** measurement is read.

The test starts at the 5,000-update checkpoints of the 25 December learners. For the AP1 timings the controller keeps learning but there is no motor, optimizer for one, action-teacher lookup or imitation loss. At cold start and after restoring the streams in each environment, I compared 43,008 observations per condition, 172,032 total. This checks the removal of teacher calls from the measurement. The command that was actually executed still enters the transition.

| Timed case | Reference | Faster | Elapsed saving |
|---|---:|---:|---:|
| Craftax, warmed 64, 24 updates per branch | 2.078 s | 1.694 s | 18.4% |
| Craftax, repeated reference | 2.078 s | 2.085 s | −0.4% |
| Maze, screening only, 4 timed updates | 2.912 s | 1.824 s | 37.4% |

In Craftax, peak allocated memory fell from 3.89 to 3.67 GiB. The relative saving from resampling the short blocks was 17.6–19.4%. That interval covers neither device clocks across nights nor training seeds. The camera result is a screening estimate. Do not multiply these rates by the full number of updates. Late updates contain four times as many observations, the shortcut teacher joins in the middle, and the eye qualifies separately. [Craftax timings](learning_craftax_price.json) · [Maze screen](scout_maze_price.json) · [AP1 scope](AP1.md)

The two unchanged Craftax runs also diverged numerically. The fast result lies between their errors on all the main visual panels. Its within-life hidden error was 2.85% higher than the first reference, while a repeat of that same reference was 4.98% higher. Across returns pooled, +0.71% and +2.09% respectively. This justifies a full run with monitoring. It cannot certify one percent equivalence. [Paired quality](learning_craftax_quality.json) · [Counts and failure limits](../20261227_ap1_shared/PREFLIGHT.md)

The full run also corrects two issues that directly affect learning. It records the preceding action separately from the executed action that generated a consequence, and delays changes to normalization until all streams have finished backward. A 256-observation update refreshes the past every 64, with recurrent gradient flow across the internal boundaries. The changed refresh schedule and semantics mean its endpoint is a comparison of **recipes**. It cannot identify the quality effect of any one optimization. [Causal checks](../20261227_ap1_shared/checks.json) · [What the old windows hide](WINDOWS.md) · [Timing in the full run](../20261227_ap1_shared/RESULTS.md)

## What would be lost by collapsing memory

These are interventions on the earlier trained weights. The following results concern separate aspects of retrieval. Silencing an answer, fixing the next question, replacing a probability distribution by its largest entry and making different heads use the same mixture have different interpretations.

![Retrieval controls](focus.png)

- **Later questions really use earlier answers.** Replacing the queries for the current target with queries from the memory-silent pass, while still answering them, raised color error on Craftax same-life returns by 116% [71%, 171%]. The corresponding effect after a long absence at a similar viewing angle in a maze was 11.8% [6.8%, 17.4%]. This rules out an explanation solely in terms of changing the earlier context frames. It does not identify a chain of explicit symbolic steps.
- **A sharp question can still need a mixture.** Sending only the most likely answer, including the option to answer nothing, cost 27.2% and 12.1% on those two panels. Preserving each head’s nonempty probability reduced the costs to 16.6% and 1.8%. The number of heads or the strongest address alone misses the role of confidence. The 16 spatial questions favored about 7.3 and 7.2 distinct real candidates for these two cases. Fewer than that were stronger than abstaining.
- **The motor uses parallel evidence.** On 9,591 memory-sensitive maze decisions giving all 32 questions in a round the same mixture cost 4.11 points [2.31, 5.95]. Cutting feedback between rounds changed 6.36% of choices with an unresolved accuracy cost. Keeping only the strongest round still lost 3.96 points. A reversal of a poor policy choice need not improve aggregate control. These data do not justify shrinking the actor to a single query.
- **Mamba can focus within one read.** Four questions are asked once. In the pilot one head moved from broad averaging to concentrating on a previously paid awakening. Forcing it to take one winner can turn an earlier life's paid event into misleading negative evidence on the first wake of a new life. On the separate panel’s 84 such trials the loss rose 0.287 [0.224, 0.354] nats when only this head was hardened. Retaining a choice to abstain and the shape of the evidence matters.

[Detailed interventions, sample counts, calibration failures and uncertainty](FOCUS.md) · [Check on the other worlds](FIRST.md) · [Sampling fewer entries](SAMPLING.md)

## Limits on adoption

The shared key moved little on the early pilot, and resetting its learned projections inside the motor affected individual choices with little net change in accuracy. This does not compare learning with fixed, learned or private keys. The deployed experiment leaves that question open. A hard-coded map of fixed fields would answer a different question. The first CPU and GPU equivalence failures, including a change in the PyTorch attention kernel at small batch sizes, are retained in [numerics](NUMERICS.md). Code, replay commands, and the separate from-scratch parent are linked in [README](README.md).
