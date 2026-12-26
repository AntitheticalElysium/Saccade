# What should the eye get before the look?

**On this pilot, the task is a cleaner way to tell the eye what is being asked.** The full motor state also contains some of that information. I found no reliable extra benefit that required sending it after supplying the task. There is a separate problem with immediate imitation as a teaching signal. A location-dependent bias in the command probabilities can make the eye appear to acquire useful evidence even if we replace the content it sees.

## Test and controls

I froze the 5,000-update agent. Its eye candidate was in shadow, so these evaluations are separate from deployed looks. I selected four factual observations per TRAIN map from 512 maps, concentrating on changes of goal, visible targets, known but absent targets and ordinary cases. All 49 feasible looks were evaluated from the same history. Ranking the correct command, predicting the visual and outcome credits, and covering the requested pixels are **separate fits**. Only the last, an isolated instrumentation check, used segmentation labels. None of the three supplied a new loss to the motor or world.

The original action was exactly recovered on 2,046 of 2,048 fitted examples and all 332 held-out observations when recomputing the observed crop. Inputs to the readouts were strictly pre-crop. All three initialization seeds used every TRAIN example. Uncertainty below reflects resampling entire held-out mazes, averaging the three fits, not independent agent trainings. The tests in the first rows were specified in [RANK.md](RANK.md). The full-state tests were follow-ups after finding the eight motor tokens encoded more than the first or the average. [Reason for adding them](BOTTLENECK.md)

## Is it the correct message that helps?

Readouts here had the best opportunity to improve the motor's immediate command likelihood. They were explicitly trained to predict **relative command utility** over locations. On 107 natural changes of instruction in 73 held-out environments, the table gives the gain in log probability of the teacher command using the correct message over exchanging messages between the two instructions on exactly that observation. Both share the complete prefix. A change of the most likely look alone does not count as improvement.

| Supplied information or exchanged part | Gain, thousandths of a nat | 95% interval |
|---|---:|---:|
| Current request alone | **+4.015** | +1.999 to +6.180 |
| Provisional action distribution | −0.149 | −0.514 to +0.211 |
| First provisional token | −0.022 | −0.935 to +0.887 |
| Average of eight | +0.820 | −0.177 to +2.481 |
| Request and first token, exchange only the request | **+3.907** | +1.578 to +6.780 |
| Request and first token, exchange only the token | +0.214 | −0.718 to +1.115 |
| Each location attends to all eight tokens | +0.040 | −0.630 to +0.850 |
| Each location attends to all eight and the request, exchange only the eight | +0.062 | −0.406 to +0.614 |
| Larger linear map over all eight | **+1.263** | +0.232 to +2.527 |

The first token changed the most likely look about 22% of the time. The request changed it about 90%. The larger, exploratory, whole-state channel did convey a small useful signal even in the independent CPU replay (+0.90 thousandths of a nat vs swapping). It had no resolved advantage over giving the request directly and its effect was unresolved in the visible and strict hidden checks. This is reason to avoid saying that the motor has nothing useful to tell the eye.

On the primary task, the request plus first token scored +4.44 thousandths versus uniform, against +2.56 for the request. The fit-to-fit difference is +1.88 [−0.65, +4.88]. With a mixed score of the predictive terms and a half-unit of the normalized command term, the fit-to-fit gain versus request was +3.01 [+0.34, +6.09]. Yet exchanging the motor message alone had effect +0.07 [−0.40, +0.53]. An improved fit can use information about the scene common to the two goals. The belief could provide such a cue too. Exchanging the two messages tests task-specific use and cannot rule out all scene effects.

## The apparatus could exploit a cue

On the visible subset where the given object was in view, fitting the same small readout directly to the fraction of the crop occupied by the target gave the task cue a **+11.9 percentage point** advantage over supplying the other cue [8.6, 15.8]. With both task and first token present, exchanging only the task cost 7.82 points, exchanging only the first token cost about zero. This was deliberately supervised to test the apparatus. The model could use the cue for a task that actually demanded it. An image-only system already has a strong shortcut here, since only three selected observations show both targets.

## The action label can reward a gaze bias

A diagnostic selector with the task earned the +4.015 number above. The hard command accuracy difference was **−0.43 points** [−1.12, +0.15], and both-commands accuracy did not reliably improve. An independent CPU realization put its command probability gain at +1.63 thousandths [−1.81, +4.67]. One cannot count that as reliable progress in control.

I retained the selected address and exchanged its pixels with those of a disjoint crop of the same image. The matched GPU control gave +4.006 thousandths and the exchanged-content treatment retained +3.730. Moving the *address* while keeping the content gave −2.239. The paired difference from changing address was +6.245 [+3.478, +9.045], versus +0.277 [−1.911, +2.496] from changing content. These are off-manifold stress tests. The natural sharp-minus-degraded difference in the CPU transfer is also unresolved. The location is itself encoded in the belief and position tags. A fixation can systematically favor one of two commands simply from where the network was asked to look.

This makes a memory-bearing interaction potentially interesting over longer delays even if the one-step gain appears weak. It also argues against adding action credit to the production eye solely from this measurement. Distinguish visual benefit from a response to the location, and verify any proposed eye with actual trajectories, posterior prediction and an independent instructor.

[Original readout results](ranking.json) · [All-token results](population.json) · [Transfers and address controls](specificity.json) · [What happened to the updated belief](PILOT.md) · [Planned closed-loop extension](GUIDED.md)
