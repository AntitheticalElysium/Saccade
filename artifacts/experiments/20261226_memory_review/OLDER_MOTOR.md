# A positive control for the goal test

A weak response to switching a hidden goal has at least three interpretations. The recorded geometry and cue may be inadequate, the route may not allow the controller to turn, or the pilot motor may not have learned to turn retrieval into a different command. To distinguish them, use the old motor on the same episodes. This is a historical **capability comparator**. Several factors differ between the models. The old controller got a mature 25.6M-frame world, a sensory template made through its own encoder, earlier motor training for 3,000 updates including its own play, and previously published coverage. The pilot trains its world and motor together with a color instruction alone and recorded advice. Neither has been optimized on the choices below.

The primary control uses the exact legal assignments from [CONSISTENT.md](CONSISTENT.md). Keep inputs as comparable as possible, including the uniform look tape, recorded actions, steps, goals, true rewards, 64-frame motor window and its first 8 excluded, 8,192 candidate sampling and teacher choices. Use the old checkpoint's actual goal pathway, the four depth constants in its recipe, and its own world. Run its history twice from reset. Check all candidate tags against the new sampled memories, causal agreement before the substitution, and the CPU reductions against their explicit definitions. Compare how often the choices change, both are right, and the assignment effect on correct action and log odds. If the old policy can answer the very same challenge, it is evidence the behavioral contrast can work. It cannot tell which of the bundled training and architecture changes caused a difference.

A separate path intervention swaps only the goal template supplied **as the visual part of the comparison**, leaving the direct motor inputs, underlying goal, memories and scene unchanged. Contrast it with swapping only the template used directly in the motor input. These are deliberately crossed cues, outside the ordinary distribution. Assess relative movement towards the alternative request and attention to both targets. This test will inform whether reinstating a compatible cue is worth testing as an initialization. Give the unmodified historical policy the priority. No code changes to any agent, no model fitting, no rollouts, CPU only.

## Historical positive control

The checkpoint at 3,000 training updates uses the pre-change motor projections. I loaded the original class at e85fcfc5, with its checkpoint, attached to the old maze world at checkpoint 10. I verified both the old spatial and motor attention reductions against their literal expressions and checked that the sampled visual support matched the pilot. The original memory scores and angular features remain the trained ones. I used the same uniform looks, legitimate goal histories and 8,192 offered entries as the main CPU comparison. This measures behavior in a fixed decision test. It is not an official live return and does not imply a repeat of the old live score at this bandwidth.

| Change between the two histories | Changed command | Both teacher choices right | Assignment advantage |
|---|---:|---:|---:|
| Old motor, change the goal naturally | 250 / 386 | **157 / 386** | +49.2 points [34.8, 63.0] |
| Only change the template in its memory comparison | 244 / 386 | **147 / 386** | +45.5 [27.5, 61.3] |
| Only change the motor’s direct goal input | 89 / 386 | **40 / 386** | +13.1 [4.7, 20.5] |
| Joint pilot, 2,500 updates, natural switch | 24 / 386 | **5 / 386** | −0.4 [−1.5, 1.2] |

The two “only” rows change one input during the motor's replay of the scored window. Both preserve other factual inputs including the original beliefs. The natural comparison replays the original and alternative histories. The explicit cue can also affect later questions through hidden states. Both individual interventions create internally conflicting cues and their effects do not add linearly.

The earlier motor's visual comparison intervention beats changing only its direct input by **27.7 points [17.1, 42.3]** on getting both commands right. There is a practical precedent for giving the *question* a compatible starting representation. It remains an engineering hypothesis whether such an initialization, more experience with incompatible goal-conditioned choices, the pretrained world, or some combination is responsible for the gap between controllers.

[Historical implementation check](prior_motor.py) · [Paired calculation](prior_scores.py) · [Scores and intervals](historical_motor.json)
