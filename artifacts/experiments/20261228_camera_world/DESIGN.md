# A location estimate the world can learn to use

**Current result** · [Final comparison of the two visual corrections](READOUT.md) · [When to use them](DURING.md) · [Results with the real eye](../20261228_ap16_candidate/RESULTS.md) · [12 h 41 min estimate](PRICE.md)

On 72 further development mazes the trained camera went from 16.77% to 25.05% on its newest usable old sample, and from 1.96 m to 1.17 m of drift. With precise movement the correction cost 2.00 points. Reliable simulated relative motion was available for the training loss. The three Mamba reads and the learned camera are live from the beginning. Keep the extra recalibration in shadow during training. The short full-controller rehearsal and the longer learning test with a uniform fixation tape answer separate questions.

**Why use motion measurements when available?** In the [joint teacher comparison](../20261228_relative_teacher/RESULTS.md), imperfect odometry in place of *every* training displacement was useful. It improved placement on new walks by 5.41 points under strong drift and by 4.42 with a comparable moderate instrument at deployment. The original command-only technique improved just 0.43 point. With no measured motion, a [symmetry of that body's command responses](../20261228_relative_teacher/RESULTS.md#through-the-actual-world-from-the-same-command-checkpoint) brought the final score to 28.05%. Commanded travel with noisy measured rotation reached 33.22%. Separately, [the round interventions](ROUNDS.md) found evidence for successive refinement of the spatial estimate and little for the need to use the previous Mamba replies so early. The [4+4 actor handoff](../20261228_aw1_camera_contract/RESULTS.md) needs the map captured before the end-of-window revision.

For AP1.6 review · [Full joint test](RESULTS.md) · [Camera evidence](../20261228_sensed_place/RESULTS.md) · [Cost](PRICE.md) · [Reproduction](GUIDE.md)

![The same views and steps scored with four combinations of visual correction](two_updates.png)

**Give Saccade one estimate of where it is, with uncertainty. Give that estimate a time.** A prediction should use what was known when it was asked. The current observation can then help locate itself, change where it is remembered and improve the future. One rigid movement must explain the apparent displacement of many surfaces. This is the useful physical constraint at the beginning of learning, before Saccade can predict good pictures.

## The sequence

1. **Before seeing.** Carry the previous estimate forward with a physically available movement reading. Otherwise use a distribution from the earlier state and the command if recorded. Predict the view and ask which old surfaces could be visible. On a robot, after a wheel turns, sensing the step before seeing the picture can be legal. Before issuing the action even that reading is unavailable.
2. **After seeing.** Estimate the distance along each ray from coarse color. Where motion creates parallax, compare the observed colors with observations from adjacent views. A single camera displacement is shared by the whole view. This supplies a gradient even when useful old places have yet to be discovered. An actual distance sensor can provide evidence too.
3. **Interpret the view with memory.** Before mixers four, five and six, Mamba can use the shared memory of situations and a geometric match to what is now visible. An answer can change the next question. Each round refines the *same* observation from the same incoming state. Crediting it three times would invent evidence. The small numerical state is a local pose and uncertainty. Mamba provides the learned judgment about which matches to trust.
4. **Remember what happened.** Append the observed contents once. Keep their sensed and estimated quantities distinguishable. Update the address of recent observations while their estimates settle. The implementation reconsiders up to 128 steps at a completed 64-step boundary. Never let an earlier query benefit from a later correction. Old endpoints and the pose used for a forecast both need the version of the map available then.
5. **Train the camera with the rest of the agent.** Keep the ordinary perception, belief, denoising, outcome, movement and eye learning. Use two extra physical lessons when the input supports them. Reproject visible surfaces across actual views. Degrade a recorded movement signal independently and ask how much of its relative path can be recovered. The learner advances, writes and asks with its own measurements. The better record is private to the loss. The optical consistency and denoising lessons are additional objectives. The results do not show that ordinary G1 alone would learn this.

In dreams there is no independent view or movement reading. A sampled movement should govern how the camera advances. A scene the world itself just drew cannot certify it was there.

## What different recordings can teach

| Evidence in the recording | Useful lesson | Limit |
|---|---|---|
| Only video | Compare the same surfaces across a pair, learning motion and distance in a common relative scale. For an unknown but fixed camera, estimate the lens across many pairs | Neither metres nor a pre-action command are identifiable in general. The second image is available only after the move |
| Video and executed controls | Add action-conditioned expectations. Test against collisions and external disturbances | In this corpus controls alone often predict motion. That breaks precisely when a command fails |
| Video and relative body motion | Supply the physical unit and a short movement reference. Corrupt a separate copy for learning | Bias accumulates. A 1,000-step sum of noisy readings is a poor global label |
| Reliable range or independent localization | Use it as separate sensory evidence or as an explicitly privileged reference | Do not compare results with different sensory access as a pure architecture gain |

The optical fit is based on the observed-view reconstruction used by [Zhou et al.](https://arxiv.org/pdf/1704.07813). Scale can be tied to measured speed as in [Guizilini et al.](https://arxiv.org/abs/1905.02693). [Gordon et al.](https://arxiv.org/pdf/1904.04998) also demonstrate calibration with view prediction. The numerical work here is narrower. A fixed square-pixel pinhole with a known principal point, a planar body, known timing and mostly static surroundings are major assumptions. On the rover I would retain relative frames and re-evaluate the actual camera, pitch, roll, speed, moving foreground, occlusion and sensor error. A six-degree-of-freedom estimator is a new implementation.

## What changes with experience

**Keep the extra reliability adjustment in shadow during AP1.** The visual correction itself belongs to the learner from the start. A separate scalar inferred from the world's own previous movement errors can adjust how much it trusts its steps. Testing both at the same time obscures the difference. In [the continuation](AT_CHECKPOINT.md) a trained agent used the adjustment without ever having used it during development. Turning it on while it was learning was slightly worse, in both groups. Use an ordinary stationary checkpoint and a small subset of earlier training journeys to fit it. Do not use the release mazes or hidden position for this. No extra movement predictor, permanently privileged action labels or new recurrent memory are needed for this test.

There are two different things sight can tell the agent. **Recognizing a landmark** can change its position estimate. **Consistent visual travel error** can change its interpretation of a step. The [measured contributions](READOUT.md) combine. The second need not require an additional network. A derivative of the same image loss already exposes the signed discrepancy. The present test uses the next observation to revise the **just completed** step only, then makes that correction available later.

This distinction has an experimental analogue. In rats the effect of changing the relation between running and landmarks could persist after the landmarks disappeared, a test that distinguishes momentary alignment from recalibration. [Jayakumar et al.](https://www.nature.com/articles/s41586-019-0939-3) In flies, experience can change which visual cues inform the compass. [Fisher et al.](https://www.nature.com/articles/s41586-019-1772-4) In primates the response to discrepancies between predicted and sensed self-motion changes during adaptation. [Brooks et al.](https://doi.org/10.1038/nn.4077) The artificial learner has not demonstrated an animal's lasting recalibration. We tested a step-specific response and observed errors over whole journeys. Neither the numerical filter nor the number of rounds is dictated by biology.

## AW1

Retain the proposed **4+4 motor** for AW1 only. Four layers can form an intention, then four more update those same tokens after a look. Expert targets belong there. Executed controls recorded in AP1 are information about what the body did. They need not be recommendations about what it *should* do. The [earlier motor comparison](../20261227_aw1_refinement/RESULTS.md) was limited to one completed fit and a different environment. The current camera comparisons do not establish an effect on action choice or return.

## Concrete review boundary

This is the time order I would check in code at every new consumer.

| Available now | Allowed use | Hold back |
|---|---|---|
| Executed command and any genuinely observed step | Form the prior and project older evidence into this view | The missing observation, corrected endpoint and uncertainty inferred from it |
| Current coarse image | Infer range and choose the sharp view | The score of any unobserved fixation |
| Observation including its fixation | Update the belief, compare movement with optic flow and match earlier places. File the posterior | Retroactive credit for drawing that same picture |
| A completed learning segment | Evaluate its movement forecast and use its residual *later* | Decisions earlier in the segment and other physical sessions |
| Completed course of experience | Re-evaluate calibration on earlier TRAIN walks. Measure costs on different worlds | Any formula fitted on DEV or a policy trained during AP1 |

For video without an action or a motion reading, an estimate from the pair is retrospective. It must be kept off the scored prior. A video of someone moving does not by itself teach how the receiving robot's motor commands work. The camera can still learn from that video. The physical instrument, calibrated camera or other evidence eventually has to tell it what a metre means.

### What I would send to a reviewer

1. [The information boundary and segment computation](session.py), [physical camera update](local.py) and [revision through time](chronology.py). The [clock versions](scaled_live.py) are an optimization of the same dependency order, tested against real eye acquisition.
2. [Movement error as evidence](felt.py), [the simplest reliability fit](scale.py) and [its stationary-versus-online test](ONGOING.md). These use the ordinary forecast rather than adding another pass through the world.
3. [The immediate image derivative](SLOPE.md) and [the low-motion exception in the data](EVENT.md). A large error at a wall can tell the agent about the world rather than the instrument. Weighting an observation by how informative it is for *this estimate* differs from weighting what is worth storing.
4. [The two decisions involved in activation](AT_CHECKPOINT.md) and [the full controlled continuation](DURING.md). Reporting a readout that can improve a frozen learner is different from requiring it to control learning.
5. [Cost](PRICE.md), [interactive schedule](clock.html) and [restart](RESTORE.md). These files are separate from the launch folder. The earlier `launch.sh` does not pick up these changes by itself. A new launch needs the reviewed code and its own source identity, with real checkpoint and eye qualification decisions.
