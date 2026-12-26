# Current cue versus a legal, sustained goal

The first counterfactual asks whether the motor can change its mind from the instruction now, controlling its entire earlier history. Except immediately after reward that is off the trained schedule. In early inspection of the first two mazes the response looked weak. This is a follow-up to separate missing access to the goal from a sensible reluctance to change a well-established intention. It uses the same probe episodes. No new fit.

For each of the 12 preselected mazes choose one alternative instruction at a legitimate boundary (the start or a new assignment after reward). It cannot name an object in contact at that boundary. Retain the actual commands, observations, reward sequence, looks, model and noise seeds through each analyzed decision. The new instruction must have caused no earlier reward, and its current hidden target and the original target must both have been seen. Prefer pairs where the two commands really differ, both targets are completely hidden for at least 65 observations and this is the alternative from the single-step test. Choose by the number of comparable decisions, independent of agent outputs, report counts and preserve zero-coverage games. Replay actual inference on that entire goal history with the same sampled memories. Measure agreement, both choices right, fraction of commands that change, the signed gain for the relevant label, attention on each goal's patches and the effect of prior payment. Compare identical alternatives in the two tests on the common subset. The counterfactual excludes any decision after a changed reward. Factual and hypothetical views come from an externally recorded player. This is a causal test of following the instruction on given states. It is not a closed-loop episode.

## Results

![Changing a hidden goal, given the same walk](goals.png)

I ran new copies of each frozen network. The offered entries, camera, actions, and earlier rewards are identical up to each analyzed choice. Ten of the twelve preselected large mazes have an eligible sustained alternative. None of these episodes had the reset contact anomaly. These are 386 decisions, often nearby in time. The intervals use ten independent environments. Repeated frames cannot replace more environments.

| Decision measure | Joint 2,500 | Joint 5,000 | Earlier full motor |
|---|---:|---:|---:|
| Changed command | 24 | 62 | 250 |
| Both choices right | 5 | 17 | 157 |
| Both choices right, percent | 1.30 [0.00, 2.50] | 4.40 [1.85, 7.67] | 40.67 [29.02, 53.87] |
| Advantage over interchanging the two labels, points | −0.39 [−1.55, 1.16] | +1.42 [−4.17, 7.59] | +49.22 [34.81, 62.96] |
| Attention shift toward the requested object, points | −0.60 [−1.33, 0.09] | +14.81 [3.48, 26.69] | +75.56 [48.64, 92.84] |

The last line chooses a question on all **other** mazes and measures how much more of its probability mass goes to each target when requested than when the other is requested. Each score is out of sample for that choice. It is deliberately more generous than averaging many unrelated questions. At 5,000 updates the pilot gives the requested target about 15.2% of this attention, against 0.39% for that same target when the alternative is requested. The earlier motor exhibits much stronger selectivity. There is evidence of **learning to ask** even in a motor that is still weak at the task.

On the larger one-step check of 905 decisions from 12 mazes, which can involve a surprise change of request, the pilot rises from 8 to 34 with both commands right, and from 38 to 113 switches. The question changes the correct versus crossed assignment by +2.76 [0.39, 5.13] points at checkpoint 2. Keeping the goal valid over a longer horizon gives no large rescue. Cases involving an already rewarded target on this specific diagnostic are concentrated heavily in one maze. See the [separate, larger previous-payoff comparison](PAID_TARGET.md).

The matched historical difference in both-correct rate at 5,000 is **36.27 points [21.94, 51.31]** in favor of the older motor. That is a meaningful positive control on the test. The old controller received a pictured goal, a mature pretrained world, and on-policy experience. It was separately trained with a more specialized key. The pilot has higher workloads shared with world learning. Attributing the difference to any single change would require a distinct experiment.

CPU-to-native top-choice agreement across the 1,344 original states at 5,000 was **95.46%**, with 96.13% agreement when the motor read nothing. Different random candidate draws and precision matter. Both instructions within a CPU pair always use the same candidate draw. Forcing a no-op cue and unfolding one step from the motor's history produced zero action changes on the parity windows. The new calculation cannot replace the native pilot table where native observations exist.

[Legal decisions](coherent_2.json) · [Full comparison](historical_motor.json) · [Larger switch panel](cue_2.json) · [Original route intervention](OLDER_MOTOR.md)
