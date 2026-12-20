# A provisional plan, a look, then a commitment

Draft for discussion. The [results](RESULTS.md) separate what works in the current system from what the evidence suggests for future stages.

## Why two decisions can inform each other

[In human visual search](https://pubmed.ncbi.nlm.nih.gov/12137141/), Bekkering and Neggers changed what participants intended to do with the target. Grasping made orientation more relevant than it was for pointing, and the change was visible in selection before the first saccade. [Jonikaitis and Deubel](https://pubmed.ncbi.nlm.nih.gov/21270450/) found separable allocations of attention to reach and saccade targets with an advantage when both shared a goal. In the other direction, changes in the target's location can [redirect a reach already underway](https://pubmed.ncbi.nlm.nih.gov/3703000/). In a macaque reach task [Cisek and Kalaska](https://pubmed.ncbi.nlm.nih.gov/15748854/) found early premotor activity representing potential reach directions followed by selection after an informative cue. The species and task matter. These results support a provisional motor state that can bias active sensing and still be revised.

A useful software precedent is [Dreamer 4 §3.3](https://arxiv.org/pdf/2509.24527). Its agent tokens read world computation while the world cannot directly read their plans. [π0](https://arxiv.org/pdf/2410.24164) gives the action stream dedicated weights and connects it to backbone information through attention. Neither study establishes that a look token has to traverse all of Saccade's layers or that predicting the demonstrator's action supplies the right gaze objective.

## Temporal order

1. Compute the scene evidence available before the crop. Reuse the same world keys and values. The pre-look state can contain memory-guided expectations that were already available from earlier steps.
2. If a provisional motor stream is enabled, keep multiple possible actions alive. Predict a distribution from the pre-look state. Its role is similar to an efference copy of a plan. This is an analogy. No command has yet been sent to the environment.
3. The eye uses only pre-look information and optionally the detached proposal. Select one sharp crop. The eye need not fixate the target of the likely motor action.
4. Acquire that evidence. Update the belief once and use the fine stream to refine the motor state. Commit the real observation once. A later action is free to contradict the original plan.
5. Only then does the selected action affect subsequent world predictions. Record the resulting experience. Hypothetical alternatives and dreams have private state.

This is a directed computation within a step. There is no algebraic cycle and no path from the expert's actual choice to the eye selecting its evidence. The reverse message is sensory evidence. Letting the motor read the eye's private preference vector too would introduce another possible shortcut. That was excluded.

**Identifiability.** If both policies see the same pre-look history H and the motor message is computed deterministically as f(H), its conditional information about the unseen scene given H is zero. It can still be a useful representation or learning bias for a finite eye. In this corpus a grasp-versus-point instruction is never independently varied while the scene is fixed. A direct human-style test needs legitimate prior knowledge of a task, goal or intended movement that could change what is useful at the same scene. A shuffling intervention checks dependence on a prediction. It does not create such a task.

## Choices for approval

* **Next AP1.** Retain the qualified architecture, the one-way pooling token after the physical blocks, the two predictive credit channels, current acuity, regular release and exploration. Train a fresh eye with the world. No independent episodic query. Keep the layerwise versions in the experiment until a genuine from-scratch comparison is warranted.
* **AW1.** Post-look motor tokens can still read the world at every layer. A small endpoint eye failing to benefit from those layers does not adjudicate a motor stream that has a different loss and evidence. Keep action credit at zero for the eye. The decision is whether to keep the provisional distribution as a shadow diagnostic or authorize a matched early AW1 trial with the forward message able to change fixation. The latter needs comparison to a body trained post-only at equal budget and genuine closed-loop decisions.
* **AL1 and the rover.** Reopen direct intention conditioning when a pre-existing goal changes the value of a look. Keep the two causal stages, replace the discrete 17-way message by a representation of candidate plans appropriate to the body, and evaluate real task return relative to a pre-look baseline. Require action-clamped dream controls before any learning from imagined gaze advantage. No additional recall objective or externally supplied fixation label.

A budget for optimization makes sense once the user selects a path and Claude's memory result determines the inputs. The first optimization check is numerical agreement on the chosen forward path before measuring throughput.
