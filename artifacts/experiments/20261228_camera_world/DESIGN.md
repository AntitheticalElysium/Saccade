# A location estimate the world can learn to use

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

There are two different things sight can tell the agent. **Recognizing a landmark** can change its position estimate. **Consistent visual travel error** can change its interpretation of a step. The [measured contributions](LINK.md) combine. The second need not require an additional network. A derivative of the same image loss already exposes the signed discrepancy. The present test uses the next observation to revise the **just completed** step only, then makes that correction available later.

This distinction has an experimental analogue. In rats the effect of changing the relation between running and landmarks could persist after the landmarks disappeared, a test that distinguishes momentary alignment from recalibration. [Jayakumar et al.](https://www.nature.com/articles/s41586-019-0939-3) In flies, experience can change which visual cues inform the compass. [Fisher et al.](https://www.nature.com/articles/s41586-019-1772-4) In primates the response to discrepancies between predicted and sensed self-motion changes during adaptation. [Brooks et al.](https://doi.org/10.1038/nn.4077) The artificial learner has not demonstrated an animal's lasting recalibration. We tested a step-specific response and observed errors over whole journeys. Neither the numerical filter nor the number of rounds is dictated by biology.

## AW1

Retain the proposed **4+4 motor** for AW1 only. Four layers can form an intention, then four more update those same tokens after a look. Expert targets belong there. Executed controls recorded in AP1 are information about what the body did. They need not be recommendations about what it *should* do. The [earlier motor comparison](../20261227_aw1_refinement/RESULTS.md) was limited to one completed fit and a different environment. The current camera comparisons do not establish an effect on action choice or return.
