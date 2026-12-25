# Can the readers identify something by what happened?

In the delay question one can learn to look at an index. That alone does not establish associative retrieval. The [content comparison](ASSOCIATION.md) gives a question about an arbitrary earlier command. On a single fixed history, ask twice for two commands whose latest occurrences were seen on opposite sides. A system that reads only the current scene, or relies on a fixed guess about which side is common, cannot answer both correctly.

The 6,688 DEV questions represent 3,344 pairs in 985 held-out games. 4,002 questions had more than one matching event in the earlier list. Each reader sees the actual command on every earlier transition. For these diagnostics only, a learned embedding of the requested command can enter the query. There is no connection from the question to the answer decoder outside the retrieval branch.

## The common cue matters

| Access | Eye, individual answers | Mamba probe, individual answers |
|---|---:|---:|
| Original reader | 50.0% | 50.0% |
| Relative time and angular normalization | 49.9% | 50.0% |
| Correct single encounter supplied | 100.0% | 98.1% |
| Only earlier occurrences of the requested command supplied, order retained | 100.0% | 99.7% |

These are averages of three fits. The restricted control uses window modulation on the eye. It narrows the candidate set without picking between occurrences. The ceiling is deliberately generous. It tests whether the receiver can use a small relevant list. We would not feed it a command-specific mask in the agent.

An intermediate test keeps every candidate. Add a dot product between two learned representations of the same kind of cue, one for the request, one for the command observed in a transition. Compare independently randomized vectors, shared vectors, and two sets that just start equal. Each condition retains the original sensory score, elapsed time, empty options and ordered heads. The eye uses the same multiplicative output across these comparisons.

| Eight-dimensional cue per head | Eye, three runs | Mamba probe, three runs |
|---|---|---|
| Different initial codes | 50.2 / 50.0 / 50.0% | 50.0 / 50.0 / 50.0% |
| Tied throughout | 97.6 / 95.7 / 100.0% | 57.8 / 50.0 / 50.0% |
| Identical start, independently trainable | **97.7 / 99.8 / 98.9%** | 83.1 / 50.0 / 50.0% |

The eye's identical-start arm got both conflicting questions right in 97.6% of cases on average and 98.3% of the repeated-command questions right individually. Rotating earlier values dropped pooled accuracy to 44.5%. The denied condition is 50.0%, with zero pairs fully correct. Simply adding the same number of random parameters or improving the window interaction did not solve the access problem.

With a **32-dimensional cue in Mamba**, independent codes remained at 50.0% in every fit. Identical starting codes reached **97.4 / 98.8 / 98.1%**, including 97.4% across repeated-command cases on average. The average best-head weight on the correct event was .912 versus .122 for independent codes. This result is at the read output, before the upper recurrent layers. The same query challenge can be solved from the available evidence without a forced lookup.

**Why the initial condition matters.** Independently initialized representations of the question and the event have no reason to agree. For an isotropic unit-variance random embedding of width d, an unrelated dot product divided by √d has standard deviation near one. Comparing a vector with itself gives mean √d. This is a prior favoring similar cues. Even when the weights are then allowed to diverge, the value path initially has a much better chance of conveying a useful message. The model still must identify which occurrence counts, route its answer and learn how that answer affects prediction. A cue identity match is partly built in by the initialization. We do not claim spontaneous discovery of matching, or that the system learned which question to ask.

[All conditions and controls](association.json) · [Gaze scores](cue_eye.json) · [Belief scores](cue_mamba.json) · [Follow-up specification](CUE.md)

## Width versus initial match strength

I crossed the two widths with two scales after seeing the width result. At 8 dimensions multiply the initial cue embeddings by √2, at 32 divide them by √2. Both tables remain free during fitting. No match mask is used.

| Initial cue configuration in Mamba | 9123 | 9124 | 9125 |
|---|---:|---:|---:|
| 8, independent, stronger | 50.0% | 50.0% | 50.0% |
| 8, aligned, default | 83.1% | 50.0% | 50.0% |
| 8, aligned, stronger | **95.8%** | **96.6%** | **95.8%** |
| 32, independent, default | 50.0% | 50.0% | 50.0% |
| 32, aligned, weaker | 96.7% | 89.5% | 50.8% |
| 32, aligned, default | **97.4%** | **98.8%** | **98.1%** |

Width alone was insufficient. Alignment and sufficient initial separation supported learning at both sizes. This contrast varies both the magnitude of similarities and the balance of the cue term against competing terms. It does not identify a universal scale. These three seeds are replications of an optimization diagnostic. They are not independent whole-agent training runs.

A real decision must also produce a useful request when no one tells it what past event matters. See [the natural prediction comparison](RESULTS.md#what-transferred-without-the-recall-task). Reusing the available incoming action as a cue did not pass that test. The offline achievement is a statement about access given an instruction, not about natural use.
